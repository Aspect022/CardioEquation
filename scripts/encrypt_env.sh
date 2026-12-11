#!/usr/bin/env bash
# Run THIS on the dev machine (where .env with the W&B key exists), in your own terminal:
#     bash scripts/encrypt_env.sh
# It encrypts .env -> .env.enc with a passphrase you choose (AES-256, PBKDF2 600k
# iterations), then commits and pushes ONLY .env.enc. On the GPU machine,
# `bash launch.sh` asks for the passphrase once and restores .env.
#
# Pick a passphrase that is short to type but not guessable, e.g. three random
# words + a number ("lamp-river-cobalt-47"). Do not reuse a real password.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
[ -f .env ] || { echo "No .env here."; exit 1; }
grep -q '^WANDB_API_KEY=.\+' .env || { echo ".env has no WANDB_API_KEY value."; exit 1; }
command -v openssl >/dev/null || { echo "openssl not found (Git Bash includes it)."; exit 1; }

read -r -s -p "Choose a passphrase: " P1; echo
read -r -s -p "Repeat it: " P2; echo
[ "$P1" = "$P2" ] || { echo "Passphrases differ."; exit 1; }
[ ${#P1} -ge 12 ] || { echo "Use at least 12 characters (e.g. lamp-river-cobalt-47)."; exit 1; }

printf '%s' "$P1" | openssl enc -aes-256-cbc -pbkdf2 -iter 600000 -md sha256 -salt -a -A \
    -in .env -out .env.enc -pass stdin
# verify round trip
printf '%s' "$P1" | openssl enc -d -aes-256-cbc -pbkdf2 -iter 600000 -md sha256 -a -A \
    -in .env.enc -pass stdin | cmp -s - .env || { echo "Verification failed."; rm -f .env.enc; exit 1; }
unset P1 P2
echo "✅ .env.enc written and verified."

git add -f .env.enc
git commit -m "Add encrypted W&B credentials (.env.enc)" >/dev/null && echo "✅ committed"
git push && echo "✅ pushed — on the GPU box: git pull && bash launch.sh"
