//! Graceful shutdown of `rustrag::api::serve_until`.

use std::fs;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use rustrag::api::{serve_until, AppState};
use rustrag::store::WorkspaceRegistry;
use rustrag::{Analyzer, Lemmatizer};

async fn get(address: std::net::SocketAddr, path: &str) -> String {
    let mut stream = TcpStream::connect(address).await.unwrap();
    let request = format!("GET {path} HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n");
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).await.unwrap();
    response
}

#[tokio::test]
async fn the_server_stops_promptly_when_asked() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root =
        std::env::temp_dir().join(format!("rustrag-shutdown-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let state = AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
        .with_default_workspace("demo");

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(serve_until(state, listener, async move {
        let _ = stopped.await;
    }));

    let health = get(address, "/health").await;
    assert!(health.starts_with("HTTP/1.1 200"), "{health}");

    let started = Instant::now();
    stop.send(()).unwrap();
    let result = tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .expect("the server must stop within 10 s")
        .unwrap();
    assert!(result.is_ok(), "{result:?}");
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(
        TcpStream::connect(address).await.is_err(),
        "the port must be closed after the stop"
    );
    let _ = fs::remove_dir_all(&root);
}
