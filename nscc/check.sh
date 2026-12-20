# Read-only checks on the login host. Keep quota and account details in Terminal.
set -e
echo "Connected to ASPIRE 2A"
for tool in qsub qstat myusage myquota sha256sum; do
    command -v "$tool" || { echo "Missing $tool" >&2; exit 1; }
done
myusage
myquota
qstat -Q normal
if type module >/dev/null 2>&1; then
    module avail miniforge3 2>&1
fi
if command -v python3 >/dev/null; then python3 --version; fi
echo "Account check finished. No job submitted."
