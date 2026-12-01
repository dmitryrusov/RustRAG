//! Optional tests against the real local models.
//!
//! They are skipped unless a service is configured, exactly like the database
//! tests:
//!
//! ```text
//! docker compose -f harness/real_models/compose.yml up -d
//! $env:RUSTRAG_TEST_EMBED_URL = "http://127.0.0.1:18082/v1"   # FRIDA-Embeddings-V2-2B
//! $env:RUSTRAG_TEST_LLM_URL   = "http://127.0.0.1:18081/v1"   # Gemma 4 E4B Q4 on llama.cpp
//! cargo test --offline --test real_models
//! ```

use rustrag::llm::{ChatClient, LlmConfig};
use serde_json::json;

fn cosine(left: &[f32], right: &[f32]) -> f32 {
    let dot: f32 = left.iter().zip(right).map(|(a, b)| a * b).sum();
    let left_norm: f32 = left.iter().map(|value| value * value).sum::<f32>().sqrt();
    let right_norm: f32 = right.iter().map(|value| value * value).sum::<f32>().sqrt();
    dot / (left_norm * right_norm)
}

async fn embed(client: &reqwest::Client, base: &str, texts: &[&str], kind: &str) -> Vec<Vec<f32>> {
    let response = client
        .post(format!("{base}/embeddings"))
        .json(&json!({ "input": texts, "input_type": kind }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    response["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| {
            item["embedding"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_f64().unwrap() as f32)
                .collect()
        })
        .collect()
}

#[tokio::test]
async fn frida_embeddings_rank_related_texts() {
    let Ok(base) = std::env::var("RUSTRAG_TEST_EMBED_URL") else {
        return;
    };
    let client = reqwest::Client::new();
    let query = "Какая обязанность у арендатора по оплате?";
    let related = "Арендатор обязан своевременно вносить арендную плату.";
    let unrelated = "Кошки спят на подоконнике.";
    let query = embed(&client, &base, &[query], "query").await.remove(0);
    let documents = embed(&client, &base, &[related, unrelated], "document").await;
    assert_eq!(documents.len(), 2);
    assert_eq!(query.len(), documents[0].len());
    assert!(query.len() >= 512, "FRIDA should return a dense vector");
    let margin = cosine(&query, &documents[0]) - cosine(&query, &documents[1]);
    assert!(margin > 0.05, "related-unrelated margin was {margin}");
}

#[tokio::test]
async fn gemma_answers_and_judges_a_citation() {
    let Ok(base) = std::env::var("RUSTRAG_TEST_LLM_URL") else {
        return;
    };
    let model = std::env::var("RUSTRAG_TEST_LLM_MODEL").unwrap_or_else(|_| "gemma-4-e4b".into());
    let client = ChatClient::new(LlmConfig::new(base, model)).unwrap();
    let chunk = "Арендатор обязан своевременно вносить арендную плату за пользование имуществом.";
    let answer = client
        .answer(
            "Кто обязан вносить арендную плату?",
            &format!("[1] docs/rent.txt\n{chunk}"),
        )
        .await
        .unwrap();
    assert!(!answer.trim().is_empty());
    if answer.contains("[1]") {
        let report = rustrag::check_citations(&client, &answer, &[(1, chunk.to_string())], 1).await;
        assert!(
            !report.checks.is_empty() || !report.errors.is_empty(),
            "the judge produced neither a verdict nor an error"
        );
    }
}
