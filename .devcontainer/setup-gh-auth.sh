#!/usr/bin/env bash
# Bootstrap `gh` auth in the devcontainer from the host-mounted `~/.netrc`.
# Safe to re-run: skips when gh already authenticates.
set -u

gh api user >/dev/null 2>&1 && exit 0

token=$(awk '
    $1 == "machine" { host = $2 }
    host == "github.com" && $1 == "password" { print $2; exit }
' "$HOME/.netrc" 2>/dev/null)

[ -n "${token:-}" ] && printf '%s' "$token" |
    gh auth login --hostname github.com --git-protocol https --with-token
