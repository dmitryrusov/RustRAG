.PHONY: all build release test lint fmt bench golden package-deb package-rpm package-windows coverage pgo sign clean

all: lint test

build:
	cargo build

release:
	cargo build --release

test:
	cargo test --all-targets
	cargo test --doc

lint:
	cargo fmt --all -- --check
	cargo clippy --all-targets -- -D warnings

fmt:
	cargo fmt --all

bench: release
	./target/release/rustrag bench --bytes 4194304 --iters 5

# Regenerate the golden corpus from the Python reference implementation.
# Requires the reference checkout at ../main (override with RUSTRAG_PY_ROOT).
golden:
	python harness/pyref.py golden --out tests/golden --count 120

package-deb:
	bash packaging/build-deb.sh

package-rpm:
	bash packaging/build-rpm.sh

package-windows:
	bash packaging/build-windows.sh

# Needs the rustup llvm-tools component; keeps target/coverage separate.
coverage:
	bash scripts/coverage.sh

pgo:
	bash scripts/pgo.sh

# Writes dist/SHA256SUMS and signs it when GPG_KEY_ID is set.
sign:
	bash packaging/sign.sh

clean:
	cargo clean
	rm -rf dist
