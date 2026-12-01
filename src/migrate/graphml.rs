//! The GraphML reader used by `rustrag migrate`.
//!
//! `networkx.write_graphml` emits `<key>` declarations that map opaque key ids
//! to attribute names, then `<node>`/`<edge>` elements carrying `<data>`
//! values. Only that shape is supported: a feed-forward reader over quick-xml,
//! with no DOM and no schema validation.

use std::collections::HashMap;

use quick_xml::events::Event;
use quick_xml::Reader;

use super::MigrationReport;
use crate::error::{Error, Result};

/// Parsed GraphML graph.
#[derive(Debug, Default)]
pub(super) struct Graph {
    pub(super) nodes: Vec<GraphNode>,
    pub(super) edges: Vec<GraphEdge>,
}

/// One GraphML node (`<node id="…">`).
#[derive(Debug, Default)]
pub(super) struct GraphNode {
    pub(super) id: String,
    pub(super) data: HashMap<String, String>,
}

/// One GraphML edge (`<edge source="…" target="…">`).
#[derive(Debug, Default)]
pub(super) struct GraphEdge {
    pub(super) source: String,
    pub(super) target: String,
    pub(super) data: HashMap<String, String>,
}

/// Parses the GraphML written by `networkx.write_graphml`.
pub(super) fn parse_graphml(text: &str, report: &mut MigrationReport) -> Result<Graph> {
    let mut reader = Reader::from_str(text);
    let mut builder = GraphBuilder::default();
    let mut saw_node = false;
    loop {
        let event = reader
            .read_event()
            .map_err(|error| Error::Message(format!("graphml: {error}")))?;
        match event {
            Event::Start(start) => {
                saw_node |= start.name().as_ref() == b"node";
                builder.start(&start, false)?;
            }
            Event::Empty(start) => {
                saw_node |= start.name().as_ref() == b"node";
                builder.start(&start, true)?;
            }
            Event::Text(text) => {
                if builder.data_key.is_some() {
                    builder.data_text.push_str(
                        &text
                            .unescape()
                            .map_err(|error| Error::Message(format!("graphml: {error}")))?,
                    );
                }
            }
            Event::CData(text) => {
                if builder.data_key.is_some() {
                    builder
                        .data_text
                        .push_str(&String::from_utf8_lossy(text.as_ref()));
                }
            }
            Event::End(end) => {
                let name = std::str::from_utf8(end.name().as_ref())
                    .map_err(|error| Error::Message(format!("graphml: {error}")))?
                    .to_string();
                builder.end(&name);
            }
            Event::Eof => break,
            _ => {}
        }
    }
    if !saw_node {
        report.warn("graphml contains no nodes");
    }
    Ok(builder.graph)
}

/// Streaming state for [`parse_graphml`].
#[derive(Debug, Default)]
struct GraphBuilder {
    keys: HashMap<String, (String, String)>,
    graph: Graph,
    node: Option<GraphNode>,
    edge: Option<GraphEdge>,
    data_key: Option<String>,
    data_text: String,
}

impl GraphBuilder {
    fn start(&mut self, start: &quick_xml::events::BytesStart<'_>, empty: bool) -> Result<()> {
        let name = start.name();
        let name = std::str::from_utf8(name.as_ref())
            .map_err(|error| Error::Message(format!("graphml: {error}")))?;
        match name {
            "key" => {
                if let (Some(id), Some(domain), Some(attr)) = (
                    attribute(start, "id")?,
                    attribute(start, "for")?,
                    attribute(start, "attr.name")?,
                ) {
                    self.keys.insert(id, (domain, attr));
                }
            }
            "node" => {
                let current = GraphNode {
                    id: attribute(start, "id")?.unwrap_or_default(),
                    ..Default::default()
                };
                if empty {
                    self.graph.nodes.push(current);
                } else {
                    self.node = Some(current);
                }
            }
            "edge" => {
                let current = GraphEdge {
                    source: attribute(start, "source")?.unwrap_or_default(),
                    target: attribute(start, "target")?.unwrap_or_default(),
                    ..Default::default()
                };
                if empty {
                    self.graph.edges.push(current);
                } else {
                    self.edge = Some(current);
                }
            }
            "data" if !empty => {
                self.data_key = attribute(start, "key")?;
                self.data_text.clear();
            }
            _ => {}
        }
        Ok(())
    }

    fn end(&mut self, name: &str) {
        match name {
            "data" => {
                let Some(key_id) = self.data_key.take() else {
                    return;
                };
                let domain = if self.edge.is_some() { "edge" } else { "node" };
                let attr = self
                    .keys
                    .get(&key_id)
                    .filter(|(key_domain, _)| key_domain == domain || key_domain == "all")
                    .map(|(_, attr)| attr.clone())
                    .unwrap_or(key_id);
                let value = std::mem::take(&mut self.data_text);
                if let Some(current) = self.edge.as_mut() {
                    current.data.insert(attr, value);
                } else if let Some(current) = self.node.as_mut() {
                    current.data.insert(attr, value);
                }
            }
            "node" => {
                if let Some(current) = self.node.take() {
                    self.graph.nodes.push(current);
                }
            }
            "edge" => {
                if let Some(current) = self.edge.take() {
                    self.graph.edges.push(current);
                }
            }
            _ => {}
        }
    }
}

fn attribute(start: &quick_xml::events::BytesStart<'_>, name: &str) -> Result<Option<String>> {
    for attr in start.attributes().with_checks(false) {
        let attr = attr.map_err(|error| Error::Message(format!("graphml: {error}")))?;
        if attr.key.as_ref() == name.as_bytes() {
            return attr
                .unescape_value()
                .map(|value| Some(value.into_owned()))
                .map_err(|error| Error::Message(format!("graphml: {error}")));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphml_unescapes_and_maps_keys() {
        let text = r#"<?xml version="1.0" encoding="utf-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
  <key id="d0" for="node" attr.name="entity_type" attr.type="string"/>
  <key id="d1" for="node" attr.name="description" attr.type="string"/>
  <key id="d2" for="edge" attr.name="weight" attr.type="double"/>
  <graph edgedefault="directed">
    <node id="Должник">
      <data key="d0">PERSON</data>
      <data key="d1">A &amp; B &lt;tag&gt;</data>
    </node>
    <node id="Кредитор"/>
    <edge source="Кредитор" target="Должник">
      <data key="d2">0.5</data>
    </edge>
  </graph>
</graphml>"#;
        let mut report = MigrationReport::default();
        let graph = parse_graphml(text, &mut report).unwrap();
        assert_eq!(graph.nodes.len(), 2);
        assert_eq!(graph.edges.len(), 1);
        assert_eq!(graph.nodes[0].data["entity_type"], "PERSON");
        assert_eq!(graph.nodes[0].data["description"], "A & B <tag>");
        assert_eq!(graph.edges[0].source, "Кредитор");
        assert_eq!(graph.edges[0].target, "Должник");
        assert_eq!(graph.edges[0].data["weight"], "0.5");
    }
}
