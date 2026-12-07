#!/usr/bin/env bash
# Download a public dataset and check its SHA-256 (and its size, when the wrapper names one).
# Run it through the fetch_dataset.sh of a benchmark folder, which sets these variables:
#   FETCH_FILE         the file name of the dataset
#   FETCH_PIN          a sha256sum line file that holds the pinned hash
#   FETCH_URL          the download address
#   FETCH_DEFAULT_DIR  the default target directory (git must ignore it)
#   FETCH_NOTICE       the license and source lines to print
#   FETCH_BYTES        the expected size in bytes (optional)
#   FETCH_PROG         the name to show in the usage line
# The script writes the file only when the hash equals the pin. It never writes a file that differs.
set -euo pipefail

target_dir="${FETCH_DEFAULT_DIR}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dir)
      if [ "$#" -lt 2 ]; then
        echo "fetch_dataset: --dir needs a directory" >&2
        exit 2
      fi
      target_dir="$2"
      shift 2
      ;;
    *)
      echo "usage: ${FETCH_PROG:-$0} [--dir DIR]" >&2
      exit 2
      ;;
  esac
done

expected="$(awk '{print $1; exit}' "${FETCH_PIN}")"
expected_bytes="${FETCH_BYTES:-}"

digest_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

size_of() {
  wc -c <"$1" | tr -d ' '
}

printf '%s\n' "${FETCH_NOTICE}"

mkdir -p "${target_dir}"
target_dir="$(cd "${target_dir}" && pwd)"
target="${target_dir}/${FETCH_FILE}"

if git -C "${target_dir}" rev-parse --is-inside-work-tree >/dev/null 2>&1 \
  && ! git -C "${target_dir}" check-ignore -q "${target}"; then
  echo "fetch_dataset: ${target_dir} is inside a git work tree and git does not ignore it." >&2
  echo "Pick a directory that git ignores or one outside the repository." >&2
  exit 1
fi

if [ -f "${target}" ] \
  && { [ -z "${expected_bytes}" ] || [ "$(size_of "${target}")" = "${expected_bytes}" ]; } \
  && [ "$(digest_of "${target}")" = "${expected}" ]; then
  echo "dataset ok: ${target} (SHA-256 ${expected:0:16}...)"
  exit 0
fi

work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
echo "downloading ${FETCH_URL}"
limit=()
if [ -n "${expected_bytes}" ]; then
  limit=(--max-filesize "${expected_bytes}")
fi
curl -sSL --fail --retry 2 ${limit[@]+"${limit[@]}"} -o "${work}/${FETCH_FILE}" "${FETCH_URL}"
if [ -n "${expected_bytes}" ] && [ "$(size_of "${work}/${FETCH_FILE}")" != "${expected_bytes}" ]; then
  echo "fetch_dataset: size mismatch. Expected ${expected_bytes} bytes, got $(size_of "${work}/${FETCH_FILE}")." >&2
  echo "The file at the source changed or the download is damaged. Nothing was written." >&2
  exit 1
fi
actual="$(digest_of "${work}/${FETCH_FILE}")"
if [ "${actual}" != "${expected}" ]; then
  echo "fetch_dataset: SHA-256 mismatch. Expected ${expected:0:16}..., got ${actual:0:16}..." >&2
  echo "The file at the source changed or the download is damaged. Nothing was written." >&2
  exit 1
fi
mv "${work}/${FETCH_FILE}" "${target}"
chmod 0644 "${target}"
echo "dataset ok: ${target} (SHA-256 ${expected:0:16}...)"
