//! Sign-in through LDAP or Active Directory.
//!
//! The directory is optional and configured by environment variables, so no
//! secret is written to the settings file:
//!
//! | Variable | Meaning |
//! |---|---|
//! | `RUSTRAG_LDAP_URL` | `ldap://host:389` or `ldaps://host:636`; unset turns the feature off |
//! | `RUSTRAG_LDAP_STARTTLS` | `true` upgrades an `ldap://` connection with StartTLS |
//! | `RUSTRAG_LDAP_TLS_INSECURE` | `true` skips certificate checks (tests only) |
//! | `RUSTRAG_LDAP_BIND_DN`, `RUSTRAG_LDAP_BIND_PASSWORD[_FILE]` | service account that searches for the user; without it the search is anonymous |
//! | `RUSTRAG_LDAP_USER_DN_TEMPLATE` | bind straight as this name, `{username}` replaced (`{username}@corp.example` for AD); no service account then |
//! | `RUSTRAG_LDAP_USER_BASE` | where users are searched (required) |
//! | `RUSTRAG_LDAP_USER_FILTER` | default `(&(objectClass=inetOrgPerson)(uid={username}))`; AD: `(&(objectClass=user)(sAMAccountName={username}))` |
//! | `RUSTRAG_LDAP_USERNAME_ATTR` | attribute that names the account in RustRAG, default `uid` (AD: `sAMAccountName`) |
//! | `RUSTRAG_LDAP_MEMBER_ATTR` | attribute of the user listing its groups, default `memberOf`; `none` turns it off |
//! | `RUSTRAG_LDAP_GROUP_BASE`, `RUSTRAG_LDAP_GROUP_FILTER` | search of groups by member, default filter `(&(objectClass=groupOfNames)(member={dn}))` |
//! | `RUSTRAG_LDAP_ADMIN_GROUPS`, `RUSTRAG_LDAP_VIEWER_GROUPS` | group DNs separated by `;` |
//! | `RUSTRAG_LDAP_DEFAULT_ROLE` | `viewer` or `none` for a user in none of the groups |
//! | `RUSTRAG_LDAP_GROUP_RULES_FILE`, `RUSTRAG_LDAP_GROUP_RULES` | JSON list of `{"group": DN or "*", "access": [workspace rules]}`: the workspace rules a group gives; see below |
//! | `RUSTRAG_LDAP_TIMEOUT_SECS` | per sign-in limit, default 10 |
//!
//! Workspace rules come from the groups too: every group of the person that is
//! listed in the rules adds its rules (`*` as the group is everybody who signs
//! in), and rules for one workspace pattern are merged by taking each flag that
//! any of them gives. The result replaces the rules stored for the account at
//! every sign-in, so the directory is the only place to change them; an account
//! in no listed group keeps the access of its role.
//!
//! A sign-in finds the user, then binds as that user with the password the
//! person typed; the directory decides whether it is right. An empty password
//! is refused before any request: most servers treat a bind with an empty
//! password as an anonymous, successful one. Every value put into a search
//! filter is escaped (RFC 4515), so a name cannot change the filter.
//!
//! Trust of an `ldaps://` or StartTLS certificate follows the system store of
//! the container; `SSL_CERT_FILE` points the server to another bundle.

use std::collections::HashMap;
use std::time::Duration;

use ldap3::{
    dn_escape, ldap_escape, LdapConnAsync, LdapConnSettings, LdapError, Scope, SearchEntry,
};

use super::users::{validate_grants, validate_username, Grant, Role};
use crate::error::{Error, Result};

const DEFAULT_USER_FILTER: &str = "(&(objectClass=inetOrgPerson)(uid={username}))";
const DEFAULT_GROUP_FILTER: &str = "(&(objectClass=groupOfNames)(member={dn}))";
/// LDAP result code `invalidCredentials`.
const INVALID_CREDENTIALS: u32 = 49;
/// Longest login name tried against the directory.
const MAX_NAME: usize = 128;

/// A person the directory accepted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LdapUser {
    /// Name of the account in RustRAG (lowercase).
    pub username: String,
    /// Role the groups give.
    pub role: Role,
    /// Distinguished name in the directory.
    pub dn: String,
    /// Workspace rules the groups give; `None` when no group rules are set up,
    /// so the rules stored for the account stay as they are.
    pub access: Option<Vec<Grant>>,
}

/// Why a sign-in did not succeed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LdapFailure {
    /// Unknown name, wrong password or no group that allows access.
    Rejected,
    /// The directory could not be asked (network, TLS, service account).
    Unavailable(String),
}

/// Directory settings.
#[derive(Clone)]
pub struct LdapConfig {
    url: String,
    starttls: bool,
    tls_insecure: bool,
    bind_dn: Option<String>,
    bind_password: Option<String>,
    bind_template: Option<String>,
    user_base: String,
    user_filter: String,
    username_attr: String,
    member_attr: Option<String>,
    group_base: Option<String>,
    group_filter: String,
    admin_groups: Vec<String>,
    viewer_groups: Vec<String>,
    default_role: Option<Role>,
    group_rules: Vec<GroupRule>,
    timeout: Duration,
}

/// The workspace rules one group gives.
#[derive(Clone, Debug, PartialEq, Eq)]
struct GroupRule {
    /// Normalized group DN, or `*` for every signed-in person.
    group: String,
    access: Vec<Grant>,
}

#[derive(serde::Deserialize)]
struct GroupRuleSpec {
    group: String,
    #[serde(default)]
    access: Vec<Grant>,
}

/// Parse and check the JSON list of group rules.
fn parse_group_rules(text: &str) -> Result<Vec<GroupRule>> {
    let specs: Vec<GroupRuleSpec> = serde_json::from_str(text).map_err(|error| {
        Error::Message(format!(
            "RUSTRAG_LDAP_GROUP_RULES is not a list of group rules: {error}"
        ))
    })?;
    let mut seen = std::collections::HashSet::new();
    let mut rules = Vec::with_capacity(specs.len());
    for spec in specs {
        let group = if spec.group.trim() == "*" {
            "*".to_string()
        } else {
            normalize_dn(&spec.group)
        };
        if group.is_empty() {
            return Err(Error::Message("a group rule has no group".into()));
        }
        if !seen.insert(group.clone()) {
            return Err(Error::Message(format!(
                "group {:?} has two entries in the group rules",
                spec.group
            )));
        }
        rules.push(GroupRule {
            group,
            access: validate_grants(spec.access)?,
        });
    }
    Ok(rules)
}

impl std::fmt::Debug for LdapConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LdapConfig")
            .field("url", &self.url)
            .field("bind_dn", &self.bind_dn)
            .field("bind_password", &self.bind_password.as_ref().map(|_| "***"))
            .field("user_base", &self.user_base)
            .finish_non_exhaustive()
    }
}

fn truthy(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Lowercase a DN and drop the blanks around `,` and `=`, so the spellings a
/// directory and an administrator use for one group compare equal.
fn normalize_dn(dn: &str) -> String {
    let blanks = |part: &str| part.split_whitespace().collect::<Vec<_>>().join(" ");
    dn.split(',')
        .map(|rdn| rdn.split('=').map(blanks).collect::<Vec<_>>().join("="))
        .collect::<Vec<_>>()
        .join(",")
        .to_lowercase()
}

fn dn_list(value: Option<String>) -> Vec<String> {
    value
        .map(|value| {
            value
                .split(';')
                .map(normalize_dn)
                .filter(|dn| !dn.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

/// Put `username` and `dn` into a filter template in one pass, escaped, so a
/// value that itself contains `{dn}` is not substituted again.
fn fill(template: &str, username: &str, dn: &str) -> String {
    let mut out = String::with_capacity(template.len() + username.len());
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        out.push_str(&rest[..start]);
        let tail = &rest[start..];
        if let Some(tail) = tail.strip_prefix("{username}") {
            out.push_str(&ldap_escape(username));
            rest = tail;
        } else if let Some(tail) = tail.strip_prefix("{dn}") {
            out.push_str(&ldap_escape(dn));
            rest = tail;
        } else {
            out.push('{');
            rest = &tail[1..];
        }
    }
    out.push_str(rest);
    out
}

impl LdapConfig {
    /// Read the configuration from the environment; `None` when
    /// `RUSTRAG_LDAP_URL` is unset or empty.
    ///
    /// # Errors
    ///
    /// A value the server cannot use: a URL that is not `ldap://` or `ldaps://`,
    /// a missing user base, a filter without `{username}`, an unreadable
    /// password file.
    pub fn from_env() -> Result<Option<Self>> {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    pub(crate) fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Option<Self>> {
        let var = |name: &str| {
            get(&format!("RUSTRAG_LDAP_{name}"))
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
        };
        let Some(url) = var("URL") else {
            return Ok(None);
        };
        if !(url.starts_with("ldap://") || url.starts_with("ldaps://")) {
            return Err(Error::Message(
                "RUSTRAG_LDAP_URL must start with ldap:// or ldaps://".into(),
            ));
        }
        let user_base = var("USER_BASE")
            .ok_or_else(|| Error::Message("RUSTRAG_LDAP_USER_BASE is required".into()))?;
        let user_filter = var("USER_FILTER").unwrap_or_else(|| DEFAULT_USER_FILTER.to_string());
        if !user_filter.contains("{username}") {
            return Err(Error::Message(
                "RUSTRAG_LDAP_USER_FILTER must contain {username}".into(),
            ));
        }
        let bind_template = var("USER_DN_TEMPLATE");
        if let Some(template) = &bind_template {
            if !template.contains("{username}") {
                return Err(Error::Message(
                    "RUSTRAG_LDAP_USER_DN_TEMPLATE must contain {username}".into(),
                ));
            }
        }
        let bind_password = match (var("BIND_PASSWORD"), var("BIND_PASSWORD_FILE")) {
            (Some(password), _) => Some(password),
            (None, Some(path)) => {
                let text = std::fs::read_to_string(&path).map_err(|error| {
                    Error::Message(format!(
                        "cannot read RUSTRAG_LDAP_BIND_PASSWORD_FILE {path}: {error}"
                    ))
                })?;
                text.lines()
                    .map(str::trim)
                    .find(|line| !line.is_empty())
                    .map(str::to_string)
            }
            (None, None) => None,
        };
        let bind_dn = var("BIND_DN");
        if bind_dn.is_some() && bind_password.is_none() {
            return Err(Error::Message(
                "RUSTRAG_LDAP_BIND_DN needs RUSTRAG_LDAP_BIND_PASSWORD or _FILE".into(),
            ));
        }
        let admin_groups = dn_list(var("ADMIN_GROUPS"));
        let viewer_groups = dn_list(var("VIEWER_GROUPS"));
        let default_role = match var("DEFAULT_ROLE").as_deref() {
            Some("viewer") => Some(Role::Viewer),
            Some("none") => None,
            Some(other) => {
                return Err(Error::Message(format!(
                    "RUSTRAG_LDAP_DEFAULT_ROLE must be viewer or none, not {other:?}"
                )))
            }
            // With a list of allowed groups the rest stay out; without any
            // list every account the directory accepts may read.
            None if viewer_groups.is_empty() => Some(Role::Viewer),
            None => None,
        };
        let member_attr = match var("MEMBER_ATTR") {
            Some(value) if value.eq_ignore_ascii_case("none") => None,
            Some(value) => Some(value),
            None => Some("memberOf".to_string()),
        };
        let group_rules = match (var("GROUP_RULES"), var("GROUP_RULES_FILE")) {
            (Some(text), _) => parse_group_rules(&text)?,
            (None, Some(path)) => {
                let text = std::fs::read_to_string(&path).map_err(|error| {
                    Error::Message(format!(
                        "cannot read RUSTRAG_LDAP_GROUP_RULES_FILE {path}: {error}"
                    ))
                })?;
                parse_group_rules(&text)?
            }
            (None, None) => Vec::new(),
        };
        let timeout = var("TIMEOUT_SECS")
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|seconds| (1..=120).contains(seconds))
            .map_or(Duration::from_secs(10), Duration::from_secs);
        Ok(Some(Self {
            url,
            starttls: var("STARTTLS").is_some_and(|value| truthy(&value)),
            tls_insecure: var("TLS_INSECURE").is_some_and(|value| truthy(&value)),
            bind_dn,
            bind_password,
            bind_template,
            user_base,
            user_filter,
            username_attr: var("USERNAME_ATTR").unwrap_or_else(|| "uid".to_string()),
            member_attr,
            group_base: var("GROUP_BASE"),
            group_filter: var("GROUP_FILTER").unwrap_or_else(|| DEFAULT_GROUP_FILTER.to_string()),
            admin_groups,
            viewer_groups,
            default_role,
            group_rules,
            timeout,
        }))
    }

    /// Directory address, without any secret.
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Whether the workspace rules of directory accounts come from the groups.
    pub(crate) fn manages_access(&self) -> bool {
        !self.group_rules.is_empty()
    }

    /// The workspace rules the groups give: each listed group adds its rules and
    /// rules for one pattern are merged flag by flag. `None` when no group rules
    /// are set up.
    pub(crate) fn rules_for(&self, groups: &[String]) -> Option<Vec<Grant>> {
        if !self.manages_access() {
            return None;
        }
        let member: Vec<String> = groups.iter().map(|group| normalize_dn(group)).collect();
        let mut merged: std::collections::BTreeMap<String, Grant> =
            std::collections::BTreeMap::new();
        for rule in &self.group_rules {
            if rule.group != "*" && !member.contains(&rule.group) {
                continue;
            }
            for grant in &rule.access {
                let entry = merged
                    .entry(grant.workspace.clone())
                    .or_insert_with(|| Grant {
                        workspace: grant.workspace.clone(),
                        ..Grant::default()
                    });
                entry.create |= grant.create;
                entry.read |= grant.read;
                entry.update |= grant.update;
                entry.delete |= grant.delete;
            }
        }
        Some(merged.into_values().collect())
    }

    /// The role the groups give; `None` when the person may not sign in.
    pub(crate) fn decide_role(&self, groups: &[String]) -> Option<Role> {
        let member = |wanted: &[String]| {
            groups
                .iter()
                .map(|group| normalize_dn(group))
                .any(|group| wanted.contains(&group))
        };
        if member(&self.admin_groups) {
            Some(Role::Admin)
        } else if member(&self.viewer_groups) {
            Some(Role::Viewer)
        } else {
            self.default_role
        }
    }

    /// Reach the directory the way a sign-in does: connect (with TLS as set),
    /// bind as the service account when there is one, and read the user base.
    /// Nobody signs in. The answer is a sentence for the settings page.
    pub async fn check(&self) -> std::result::Result<String, String> {
        let work = async {
            let settings = LdapConnSettings::new()
                .set_conn_timeout(self.timeout)
                .set_starttls(self.starttls)
                .set_no_tls_verify(self.tls_insecure);
            let (connection, mut ldap) = LdapConnAsync::with_settings(settings, &self.url)
                .await
                .map_err(|error| format!("нет соединения с каталогом: {error}"))?;
            ldap3::drive!(connection);
            let result = async {
                let mut notes = vec![if self.starttls {
                    "StartTLS включён"
                } else if self.url.starts_with("ldaps://") {
                    "TLS (ldaps)"
                } else {
                    "без шифрования"
                }];
                if let (Some(dn), Some(secret)) = (&self.bind_dn, &self.bind_password) {
                    match bind(&mut ldap, dn, secret).await {
                        Ok(()) => notes.push("служебная запись принята"),
                        Err(LdapFailure::Rejected) => {
                            return Err(
                                "служебная запись отклонена: неверное имя или пароль".to_string()
                            )
                        }
                        Err(LdapFailure::Unavailable(reason)) => {
                            return Err(format!("вход служебной записи не удался: {reason}"))
                        }
                    }
                } else if self.bind_template.is_some() {
                    notes.push("вход прямой, служебной записи нет: база проверяется анонимно");
                } else {
                    notes.push("поиск анонимный");
                }
                let (found, _) = ldap
                    .search(&self.user_base, Scope::Base, "(objectClass=*)", vec!["1.1"])
                    .await
                    .map_err(|error| format!("база пользователей не читается: {error}"))?
                    .success()
                    .map_err(|error| format!("база пользователей не читается: {error}"))?;
                if found.is_empty() {
                    return Err("база пользователей не найдена".to_string());
                }
                Ok(format!(
                    "Каталог отвечает, база пользователей найдена ({}).",
                    notes.join(", ")
                ))
            }
            .await;
            let _ = ldap.unbind().await;
            result
        };
        match tokio::time::timeout(self.timeout, work).await {
            Ok(result) => result,
            Err(_) => Err("каталог не ответил вовремя".to_string()),
        }
    }

    /// Check a name and password against the directory.
    ///
    /// # Errors
    ///
    /// [`LdapFailure::Rejected`] for anything the person can fix,
    /// [`LdapFailure::Unavailable`] when the directory could not be asked.
    pub async fn authenticate(
        &self,
        username: &str,
        password: &str,
    ) -> std::result::Result<LdapUser, LdapFailure> {
        let username = username.trim();
        if username.is_empty()
            || password.is_empty()
            || username.len() > MAX_NAME
            || username.chars().any(char::is_control)
        {
            return Err(LdapFailure::Rejected);
        }
        match tokio::time::timeout(self.timeout, self.session(username, password)).await {
            Ok(result) => result,
            Err(_) => Err(LdapFailure::Unavailable(
                "the directory did not answer in time".into(),
            )),
        }
    }

    async fn session(
        &self,
        username: &str,
        password: &str,
    ) -> std::result::Result<LdapUser, LdapFailure> {
        let settings = LdapConnSettings::new()
            .set_conn_timeout(self.timeout)
            .set_starttls(self.starttls)
            .set_no_tls_verify(self.tls_insecure);
        let (connection, mut ldap) = LdapConnAsync::with_settings(settings, &self.url)
            .await
            .map_err(unavailable)?;
        ldap3::drive!(connection);
        let result = self.lookup(&mut ldap, username, password).await;
        let _ = ldap.unbind().await;
        result
    }

    async fn lookup(
        &self,
        ldap: &mut ldap3::Ldap,
        username: &str,
        password: &str,
    ) -> std::result::Result<LdapUser, LdapFailure> {
        let mut attrs = vec![self.username_attr.as_str()];
        if let Some(member) = &self.member_attr {
            attrs.push(member.as_str());
        }
        let entry = if let Some(template) = &self.bind_template {
            // The person binds first; what the directory lets them read about
            // themselves is enough to name the account and its groups.
            let dn = template.replace("{username}", &dn_escape(username));
            bind(ldap, &dn, password).await?;
            self.find(ldap, username, &attrs).await?
        } else {
            if let (Some(dn), Some(secret)) = (&self.bind_dn, &self.bind_password) {
                bind_service(ldap, dn, secret).await?;
            }
            let entry = self.find(ldap, username, &attrs).await?;
            bind(ldap, &entry.dn, password).await?;
            // Groups are read with the rights of the service account again.
            if let (Some(dn), Some(secret)) = (&self.bind_dn, &self.bind_password) {
                bind_service(ldap, dn, secret).await?;
            }
            entry
        };
        let mut groups = Vec::new();
        if let Some(member) = &self.member_attr {
            groups.extend(attribute(&entry.attrs, member));
        }
        if let Some(base) = &self.group_base {
            let filter = fill(&self.group_filter, username, &entry.dn);
            let (found, _) = ldap
                .search(base, Scope::Subtree, &filter, vec!["1.1"])
                .await
                .map_err(unavailable)?
                .success()
                .map_err(unavailable)?;
            groups.extend(found.into_iter().map(|row| SearchEntry::construct(row).dn));
        }
        let role = self.decide_role(&groups).ok_or(LdapFailure::Rejected)?;
        let name = attribute(&entry.attrs, &self.username_attr)
            .into_iter()
            .next()
            .unwrap_or_else(|| username.to_string())
            .to_lowercase();
        if validate_username(&name).is_err() {
            eprintln!(
                "rustrag: LDAP account {:?} has a name RustRAG cannot keep",
                name
            );
            return Err(LdapFailure::Rejected);
        }
        let access = self.rules_for(&groups);
        Ok(LdapUser {
            username: name,
            role,
            dn: entry.dn,
            access,
        })
    }

    /// The one entry of `username`; none or several are a refusal.
    async fn find(
        &self,
        ldap: &mut ldap3::Ldap,
        username: &str,
        attrs: &[&str],
    ) -> std::result::Result<SearchEntry, LdapFailure> {
        let filter = fill(&self.user_filter, username, "");
        let (found, _) = ldap
            .search(&self.user_base, Scope::Subtree, &filter, attrs.to_vec())
            .await
            .map_err(unavailable)?
            .success()
            .map_err(unavailable)?;
        let mut entries: Vec<SearchEntry> = found.into_iter().map(SearchEntry::construct).collect();
        match entries.len() {
            1 => Ok(entries.remove(0)),
            0 => Err(LdapFailure::Rejected),
            _ => {
                eprintln!("rustrag: the LDAP filter found several accounts for one name; refused");
                Err(LdapFailure::Rejected)
            }
        }
    }
}

fn unavailable(error: impl std::fmt::Display) -> LdapFailure {
    LdapFailure::Unavailable(error.to_string())
}

/// Values of an attribute, whatever the case the server spells its name in.
fn attribute(attrs: &HashMap<String, Vec<String>>, name: &str) -> Vec<String> {
    attrs
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, values)| values.clone())
        .unwrap_or_default()
}

/// Bind as the person: a wrong password is a refusal, not an outage.
async fn bind(
    ldap: &mut ldap3::Ldap,
    dn: &str,
    password: &str,
) -> std::result::Result<(), LdapFailure> {
    match ldap.simple_bind(dn, password).await {
        Ok(result) if result.rc == 0 => Ok(()),
        Ok(result) if result.rc == INVALID_CREDENTIALS => Err(LdapFailure::Rejected),
        Ok(result) => Err(LdapFailure::Unavailable(format!(
            "bind refused with code {}",
            result.rc
        ))),
        Err(LdapError::LdapResult { result }) if result.rc == INVALID_CREDENTIALS => {
            Err(LdapFailure::Rejected)
        }
        Err(error) => Err(unavailable(error)),
    }
}

/// Bind as the service account: a refusal here is a configuration problem.
async fn bind_service(
    ldap: &mut ldap3::Ldap,
    dn: &str,
    password: &str,
) -> std::result::Result<(), LdapFailure> {
    match bind(ldap, dn, password).await {
        Err(LdapFailure::Rejected) => Err(LdapFailure::Unavailable(
            "the service account was refused".into(),
        )),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(vars: &[(&str, &str)]) -> Result<Option<LdapConfig>> {
        let map: HashMap<String, String> = vars
            .iter()
            .map(|(key, value)| (format!("RUSTRAG_LDAP_{key}"), (*value).to_string()))
            .collect();
        LdapConfig::from_lookup(|name| map.get(name).cloned())
    }

    fn basic() -> Vec<(&'static str, &'static str)> {
        vec![
            ("URL", "ldap://directory:389"),
            ("USER_BASE", "ou=people,dc=example,dc=org"),
        ]
    }

    #[test]
    fn without_a_url_the_feature_is_off() {
        assert!(config(&[]).unwrap().is_none());
        assert!(config(&[("URL", "  ")]).unwrap().is_none());
    }

    #[test]
    fn a_misconfiguration_is_refused_at_start() {
        let refused = |vars: &[(&str, &str)]| config(vars).unwrap_err().to_string();
        assert!(refused(&[("URL", "http://x"), ("USER_BASE", "dc=x")]).contains("ldap://"));
        assert!(refused(&[("URL", "ldap://x")]).contains("USER_BASE"));
        let mut vars = basic();
        vars.push(("USER_FILTER", "(uid=fixed)"));
        assert!(refused(&vars).contains("{username}"));
        let mut vars = basic();
        vars.push(("BIND_DN", "cn=svc,dc=x"));
        assert!(refused(&vars).contains("BIND_PASSWORD"));
        let mut vars = basic();
        vars.push(("DEFAULT_ROLE", "boss"));
        assert!(refused(&vars).contains("DEFAULT_ROLE"));
    }

    #[test]
    fn the_password_never_reaches_the_debug_text() {
        let mut vars = basic();
        vars.extend([
            ("BIND_DN", "cn=svc,dc=x"),
            ("BIND_PASSWORD", "s3cret-value"),
        ]);
        let text = format!("{:?}", config(&vars).unwrap().unwrap());
        assert!(!text.contains("s3cret-value"), "{text}");
        assert!(text.contains("***"));
    }

    #[test]
    fn filter_values_are_escaped_and_not_substituted_twice() {
        assert_eq!(
            fill("(uid={username})", "a*)(uid=*", ""),
            "(uid=a\\2a\\29\\28uid=\\2a)"
        );
        assert_eq!(
            fill("(&(member={dn})(cn={username}))", "{dn}", "cn=x,dc=y"),
            "(&(member=cn=x,dc=y)(cn={dn}))"
        );
        assert_eq!(fill("(x={other})", "u", "d"), "(x={other})");
    }

    #[test]
    fn dns_compare_without_case_and_blanks() {
        assert_eq!(
            normalize_dn(" CN=Rustrag-Admins , OU=Groups,DC=Example, DC=org "),
            "cn=rustrag-admins,ou=groups,dc=example,dc=org"
        );
        assert_eq!(normalize_dn("cn=Two  Words,dc=x"), "cn=two words,dc=x");
    }

    #[test]
    fn groups_decide_the_role() {
        let mut vars = basic();
        vars.extend([
            ("ADMIN_GROUPS", "cn=admins,ou=groups,dc=example,dc=org"),
            (
                "VIEWER_GROUPS",
                "cn=readers,ou=groups,dc=example,dc=org; cn=staff,ou=groups,dc=example,dc=org",
            ),
        ]);
        let config = config(&vars).unwrap().unwrap();
        let groups =
            |names: &[&str]| -> Vec<String> { names.iter().map(|n| (*n).to_string()).collect() };
        assert_eq!(
            config.decide_role(&groups(&["CN=Admins, OU=Groups, DC=example, DC=org"])),
            Some(Role::Admin)
        );
        assert_eq!(
            config.decide_role(&groups(&["cn=staff,ou=groups,dc=example,dc=org"])),
            Some(Role::Viewer)
        );
        // Both: the higher role wins.
        assert_eq!(
            config.decide_role(&groups(&[
                "cn=readers,ou=groups,dc=example,dc=org",
                "cn=admins,ou=groups,dc=example,dc=org"
            ])),
            Some(Role::Admin)
        );
        // A list of allowed groups keeps the others out.
        assert_eq!(config.decide_role(&groups(&["cn=other,dc=x"])), None);
        assert_eq!(config.decide_role(&[]), None);
    }

    #[test]
    fn without_group_lists_every_account_may_read() {
        let config = config(&basic()).unwrap().unwrap();
        assert_eq!(config.decide_role(&[]), Some(Role::Viewer));
        let mut vars = basic();
        vars.push(("DEFAULT_ROLE", "none"));
        assert_eq!(config_of(&vars).decide_role(&[]), None);
    }

    fn config_of(vars: &[(&str, &str)]) -> LdapConfig {
        config(vars).unwrap().unwrap()
    }

    fn rules(json: &str) -> LdapConfig {
        let mut vars = basic();
        vars.push(("GROUP_RULES", json));
        config(&vars).unwrap().unwrap()
    }

    fn flags(grant: &Grant) -> String {
        format!(
            "{}{}{}{}",
            if grant.create { "c" } else { "" },
            if grant.read { "r" } else { "" },
            if grant.update { "u" } else { "" },
            if grant.delete { "d" } else { "" }
        )
    }

    #[test]
    fn group_rules_are_checked_at_start() {
        let refused = |json: &str| {
            let mut vars = basic();
            vars.push(("GROUP_RULES", json));
            config(&vars).unwrap_err().to_string()
        };
        assert!(refused("not json").contains("GROUP_RULES"));
        assert!(refused(r#"[{"group":""}]"#).contains("no group"));
        assert!(
            refused(r#"[{"group":"cn=a,dc=x"},{"group":"CN=A, DC=x"}]"#).contains("two entries")
        );
        assert!(
            refused(r#"[{"group":"cn=a,dc=x","access":[{"workspace":"a b","read":true}]}]"#)
                .contains("workspace rule")
        );
        assert!(!config(&basic()).unwrap().unwrap().manages_access());
        assert!(
            rules("[]").rules_for(&[]).is_none(),
            "an empty list sets nothing up"
        );
    }

    #[test]
    fn each_listed_group_adds_its_rules_and_flags_merge() {
        let config = rules(
            r#"[
              {"group": "*", "access": [{"workspace": "*"}]},
              {"group": "cn=readers,ou=groups,dc=example,dc=org", "access": [{"workspace": "gost*", "read": true}, {"workspace": "notes", "read": true}]},
              {"group": "CN=Editors, OU=Groups, DC=example, DC=org", "access": [{"workspace": "notes", "create": true, "update": true}]}
            ]"#,
        );
        let groups =
            |names: &[&str]| -> Vec<String> { names.iter().map(|n| (*n).to_string()).collect() };
        // Nobody listed: only the baseline for everybody.
        let none = config.rules_for(&groups(&["cn=other,dc=x"])).unwrap();
        assert_eq!(none.len(), 1);
        assert_eq!(
            (none[0].workspace.as_str(), flags(&none[0]).as_str()),
            ("*", "")
        );
        // Both groups: notes gets read from one and create+update from the other.
        let both = config
            .rules_for(&groups(&[
                "CN=Readers,OU=Groups,DC=example,DC=org",
                "cn=editors,ou=groups,dc=example,dc=org",
            ]))
            .unwrap();
        let find = |name: &str| both.iter().find(|g| g.workspace == name).map(flags);
        assert_eq!(find("notes").as_deref(), Some("cru"));
        assert_eq!(find("gost*").as_deref(), Some("r"));
        assert_eq!(find("*").as_deref(), Some(""));
        // Deterministic order, so the stored rules do not shuffle between sign-ins.
        let names: Vec<&str> = both.iter().map(|g| g.workspace.as_str()).collect();
        assert_eq!(names, ["*", "gost*", "notes"]);
    }

    #[tokio::test]
    async fn an_empty_password_is_refused_without_a_connection() {
        // The address cannot be reached: the refusal must come first, because
        // a bind with an empty password succeeds anonymously on most servers.
        let mut vars = basic();
        vars[0] = ("URL", "ldap://127.0.0.1:1");
        let config = config_of(&vars);
        assert_eq!(
            config.authenticate("alice", "").await,
            Err(LdapFailure::Rejected)
        );
        assert_eq!(
            config.authenticate("", "secret").await,
            Err(LdapFailure::Rejected)
        );
        assert_eq!(
            config.authenticate("a\nb", "secret").await,
            Err(LdapFailure::Rejected)
        );
        let long = "x".repeat(MAX_NAME + 1);
        assert_eq!(
            config.authenticate(&long, "secret").await,
            Err(LdapFailure::Rejected)
        );
    }

    #[tokio::test]
    async fn an_unreachable_directory_is_an_outage_not_a_refusal() {
        let mut vars = basic();
        vars[0] = ("URL", "ldap://127.0.0.1:1");
        vars.push(("TIMEOUT_SECS", "2"));
        let result = config_of(&vars).authenticate("alice", "secret").await;
        assert!(
            matches!(result, Err(LdapFailure::Unavailable(_))),
            "{result:?}"
        );
    }
}
