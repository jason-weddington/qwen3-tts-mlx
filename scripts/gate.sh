#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."

mode=${1:-}
case "$mode" in
    merge) tools=(cargo rustfmt typos cargo-clippy cargo-nextest cargo-deny cargo-machete) ;;
    pre-commit) tools=(cargo rustfmt typos cargo-clippy) ;;
    *) printf 'usage: %s {merge|pre-commit}\n' "$0" >&2; exit 2 ;;
esac

for tool in "${tools[@]}"; do
    command -v "$tool" >/dev/null || { printf 'gate: missing tool %s\n' "$tool" >&2; exit 1; }
done

step() {
    local name=$1
    shift
    printf 'gate: %s\n' "$name"
    "$@" || { local status=$?; printf 'gate: %s FAILED\n' "$name" >&2; exit "$status"; }
}

step fmt cargo fmt --all --check
step typos typos
step clippy cargo clippy --locked --workspace --all-targets -- -D warnings
if [[ "$mode" == merge ]]; then
    step nextest cargo nextest run --locked --workspace
    step doctests cargo test --locked --workspace --doc
    step deny cargo deny --locked check
    step machete cargo machete
fi
