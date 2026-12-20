#!/bin/bash
# Run from the project directory or double-click in Finder.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
case "${1:-check}" in
    pack) exec .venv/bin/python nscc/pack.py ;;
    check|login|stage) ;;
    *) echo "Usage: ./NSCC.command [check|login|pack|stage]" >&2; exit 2 ;;
esac
read -r -p 'NSCC login ID from user.nscc.sg (without the domain): ' login
if [[ ! "$login" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    echo 'Use the assigned NSCC ID only.' >&2
    exit 2
fi
host="$login@aspire2a.nus.edu.sg"
# ASPIRE 2A disabled SSH key login in June 2026.
ssh_options=(-o ConnectTimeout=15 -o PubkeyAuthentication=no -o ForwardAgent=no)
echo "Using NUS nVPN and Mac SSH. Enter credentials only in Terminal."
if [[ "${1:-check}" == login ]]; then
    exec ssh "${ssh_options[@]}" -o NumberOfPasswordPrompts=1 -t "$host"
fi
if [[ "${1:-check}" == check ]]; then
    ssh "${ssh_options[@]}" "$host" 'bash -l -s' < nscc/check.sh
    exit
fi
archive=$(.venv/bin/python nscc/pack.py)
digest=$(shasum -a 256 "$archive" | cut -d' ' -f1)
folder="qwen17-${digest:0:12}"
echo "Staging private pilot and scripts under ~/$folder. No jobs will be submitted."
ssh "${ssh_options[@]}" "$host" "set -eu
umask 077
mkdir -p '$folder'
cd '$folder'
chmod 700 .
tmp=\$(mktemp -d .upload.XXXXXXXX)
trap 'rm -rf \"\$tmp\"' EXIT
cat > \"\$tmp/input.tar.gz\"
echo '$digest  '\"\$tmp/input.tar.gz\" | sha256sum -c -
if test -e project; then echo 'Already staged. Existing project kept.'; exit 0; fi
mkdir \"\$tmp/project\"
tar -xzf \"\$tmp/input.tar.gz\" -C \"\$tmp/project\"
mv \"\$tmp/project\" project
echo 'Ready in ~/$folder/project'" < "$archive"
