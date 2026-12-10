#!/usr/bin/env bash
# Install Ubuntu packages on a GitHub-hosted runner, making sure the Ubuntu archive is configured first.
#
#   bash scripts/ci_apt_install.sh libportaudio2 pulseaudio
#
# Why (2026-12-09): on one runner of the ubuntu-26.04 image 20261207.23 (Cloud: AWS, us-west-2, per its "Set up job"
# log), `apt-get update` read no Ubuntu source and fetched only packages.microsoft.com, so the install died with
# "Unable to locate package" (run 48467118560, job 148881850385). An Azure runner of the same image, about an hour
# later, read the mirror list its ubuntu.sources points at (mirror+file:/etc/apt/apt-mirrors.txt) and installed
# normally (#1945's run); every passing job was on Azure. AWS-vs-Azure fits that one failure but is a hypothesis from
# n=1, and the failing runner's files were never logged. The check therefore runs on every runner and reads apt's OWN view after an update (`apt-cache policy`: an `o=Ubuntu`
# release for this release pocket, a=<codename> and not only -security, carrying both main and universe), not a
# guess at the file layout. When it is missing, a deb822 source for the runner's codename is written once and the
# update is repeated; still missing (or no Ubuntu keyring to sign it with) is a hard failure, exit 4: it never
# installs without the archive. The sources and the mirror list are logged first, so a bad runner records its state.
# Every hosted-runner apt site in the workflows goes through here
# (tests/unit/test_ci_workflow_shape.py::test_every_hosted_runner_apt_install_goes_through_the_archive_check).
#
# --root PREFIX (tests only) prefixes every filesystem path the script reads or writes.
set -euo pipefail

ROOT=""
if [ "${1:-}" = "--root" ]; then
  ROOT="$2"
  shift 2
fi
if [ "$#" -eq 0 ]; then
  echo "usage: ci_apt_install.sh [--root PREFIX] [apt-get install option...] PACKAGE..." >&2
  exit 2
fi

OS_RELEASE="$ROOT/etc/os-release"
SOURCES_DIR="$ROOT/etc/apt/sources.list.d"
ADDED="$SOURCES_DIR/maxim-ci-ubuntu-archive.sources"

ID=$(sed -n 's/^ID=//p' "$OS_RELEASE" | tr -d '"')
CODENAME=$(sed -n 's/^VERSION_CODENAME=//p' "$OS_RELEASE" | tr -d '"')
if [ "$ID" != "ubuntu" ] || [ -z "$CODENAME" ]; then
  echo "ci_apt_install: not an Ubuntu runner (ID=$ID VERSION_CODENAME=$CODENAME); refusing" >&2
  exit 2
fi

APT_OPTS=(-o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 -o DPkg::Lock::Timeout=60)

echo "::group::apt sources on this image ($CODENAME)"
for f in "$ROOT/etc/apt/sources.list" "$SOURCES_DIR"/*; do
  [ -f "$f" ] || continue
  echo "== $f"
  grep -E '^[[:space:]]*(deb |URIs:|Suites:|Components:|Enabled:)' "$f" || echo "   (no source entries)"
done
MIRRORS="$ROOT/etc/apt/apt-mirrors.txt"
if [ -f "$MIRRORS" ]; then
  echo "== $MIRRORS"
  cat "$MIRRORS" || echo "   (unreadable)"
else
  echo "== $MIRRORS: absent"
fi
echo "::endgroup::"

# One line per fetched index, e.g. "release v=26.04,o=Ubuntu,a=resolute,n=resolute,l=Ubuntu,c=universe,b=amd64".
# a= (the suite), not only n=: every pocket's Release says Codename: resolute, and a security-only source lacks the
# release pocket's packages. The last grep writes to /dev/null rather than -q: under pipefail an early -q exit can
# SIGPIPE the grep before it and fail the pipeline on a real match.
archive_has() {
  apt-cache policy | grep -E '^[[:space:]]*release ' | grep 'o=Ubuntu,' | grep "a=$CODENAME," | grep "c=$1," > /dev/null
}
archive_ready() { archive_has main && archive_has universe; }

sudo apt-get "${APT_OPTS[@]}" update
if ! archive_ready; then
  case "$(dpkg --print-architecture)" in
    amd64 | i386) MIRROR="http://archive.ubuntu.com/ubuntu/" ;;
    *) MIRROR="http://ports.ubuntu.com/ubuntu-ports/" ;;
  esac
  KEYRING=""
  for k in "$ROOT/usr/share/keyrings/ubuntu-archive-keyring.gpg" "$ROOT/usr/share/keyrings/ubuntu-archive-keyring.pgp"; do
    if [ -f "$k" ]; then
      KEYRING="${k#"$ROOT"}"
      break
    fi
  done
  if [ -z "$KEYRING" ]; then
    echo "ci_apt_install: no Ubuntu archive configured for $CODENAME and no Ubuntu archive keyring to add it with" >&2
    exit 4
  fi
  echo "ci_apt_install: no Ubuntu archive (main + universe) for $CODENAME is configured; adding $MIRROR" >&2
  printf 'Types: deb\nURIs: %s\nSuites: %s %s-updates %s-security\nComponents: main universe\nSigned-By: %s\n' \
    "$MIRROR" "$CODENAME" "$CODENAME" "$CODENAME" "$KEYRING" | sudo tee "$ADDED" > /dev/null
  sudo apt-get "${APT_OPTS[@]}" update
  if ! archive_ready; then
    echo "ci_apt_install: the Ubuntu archive for $CODENAME is still not configured after adding $ADDED" >&2
    exit 4
  fi
fi

sudo apt-get "${APT_OPTS[@]}" install -y "$@"
