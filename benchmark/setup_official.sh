#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SHA=e086cb97425d636bddd3151ac0843a811c9ac932
DEST="$HERE/official"
if [[ -e "$DEST" ]]; then
    if [[ -f "$DEST/UPSTREAM_COMMIT" && $(cat "$DEST/UPSTREAM_COMMIT") == "$SHA" ]]; then
        echo "Official source already installed: $SHA"
        exit 0
    fi
    echo "Refusing to overwrite existing $DEST" >&2; exit 1
fi
TMP=$(mktemp -d "$HERE/.setup.XXXXXX")
trap 'rm -rf -- "$TMP"' EXIT
mkdir "$TMP/repo" "$TMP/source"
git -C "$TMP/repo" init -q
git -C "$TMP/repo" fetch --no-tags --depth=1 https://github.com/Aboriginer/HFS-SDE.git "$SHA"
ACTUAL=$(git -C "$TMP/repo" rev-parse FETCH_HEAD)
[[ "$ACTUAL" == "$SHA" ]]
git -C "$TMP/repo" archive "$SHA" -- models configs utils op sampling.py sde_lib.py mask/low_frequency_acs16.mat README.md | tar -xf - -C "$TMP/source"
printf '%s\n' "$SHA" > "$TMP/source/UPSTREAM_COMMIT"
mv -- "$TMP/source" "$DEST"
echo "Official source installed: $DEST ($SHA)"
