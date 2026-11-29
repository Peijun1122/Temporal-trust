#!/usr/bin/env bash
# RFC 3161 time stamp of an xcal registration folder (xcal contract section 8, WP-E). Only the SHA-256 of SHA256SUMS
# leaves the server: the query holds that hash, a nonce and the request for the authority's certificate, no file.
#
#   bash xscripts/xstamp.sh <registration folder>   (x11.sh STAGE=xstamp runs it on the newest one, in the foreground)
#   bash xscripts/xstamp.sh --selftest              (offline check of the reply parsing; ends XSTAMP SELFTEST ...)
#
# Inside the folder (written by xscripts/xfreeze.py) it runs
#   openssl ts -query -data SHA256SUMS -sha256 -cert -out SHA256SUMS.tsq
#   curl -sS --max-time 60 -H 'Content-Type: application/timestamp-query' --data-binary @SHA256SUMS.tsq \
#        -o SHA256SUMS.tsr http://timestamp.digicert.com
#   openssl ts -reply -in SHA256SUMS.tsr -text          (prints the status and the time)
# and checks that the reply is granted, that its message imprint is the SHA-256 of SHA256SUMS (sha256sum SHA256SUMS)
# and that it carries the nonce of the query. The query and the reply are written under temporary names
# (SHA256SUMS.tsq.part<pid>, SHA256SUMS.tsr.part<pid>) and get their final names only when complete; the reply only
# after the checks. A reply that fails them is kept as SHA256SUMS.tsr.rejected_<time>_<pid> for inspection
# (xcal.freeze.verify accepts SHA256SUMS.* files beside the frozen ones). A SHA256SUMS.tsq of an earlier attempt is reused when it holds
# the same hash. Refuses (exit 1) when <folder>/SHA256SUMS is missing or SHA256SUMS.tsr exists already; any failure
# prints [!] and the commands to retry by hand (exit 1). SHA256SUMS itself is only read: never changed or deleted.
# OpenSSL 1.1 prints trailing 0x00/0x20 bytes of the imprint as '<SPACES/NULS>'; the comparison accepts exactly that.
# Variables: TSA_URL (default http://timestamp.digicert.com, the authority of the 2026-11-26 registration token).
# Needs bash, openssl (1.1 or 3), curl, sha256sum and awk.
set -uo pipefail

TAG="[xstamp]"
TSA_URL="${TSA_URL:-http://timestamp.digicert.com}"
REG=""
part=""
qpart=""

say() { echo "$TAG $*"; }

retry_help() {
  say "[!] nothing was deleted; retry by hand (only the SHA-256 of SHA256SUMS leaves the machine):"
  echo "    cd ${REG:-<registration folder>}"
  echo "    openssl ts -query -data SHA256SUMS -sha256 -cert -out SHA256SUMS.tsq    # skip when SHA256SUMS.tsq exists"
  echo "    curl -sS --max-time 60 -H 'Content-Type: application/timestamp-query' --data-binary @SHA256SUMS.tsq -o SHA256SUMS.tsr $TSA_URL"
  echo "    openssl ts -reply -in SHA256SUMS.tsr -text    # Status: Granted; 'Message data' must equal the next line"
  echo "    sha256sum SHA256SUMS"
  echo "    (move a SHA256SUMS.tsr that fails this check aside before running bash xscripts/xstamp.sh again)"
}

fail() { say "[!] $*"; retry_help; exit 1; }

reject() {   # keep the downloaded reply for inspection under a name that never blocks a retry, then fail
  local keep
  keep="SHA256SUMS.tsr.rejected_$(date +%Y%m%d_%H%M%S)_$$"
  if [ -n "$part" ] && [ -f "$part" ] && mv "$part" "$keep"; then
    say "[!] the reply is kept as $REG/$keep"
  fi
  fail "$@"
}

cleanup() {   # only this run's temporary files; never SHA256SUMS, SHA256SUMS.tsq or SHA256SUMS.tsr
  if [ -n "$part" ]; then rm -f "$part"; fi
  if [ -n "$qpart" ]; then rm -f "$qpart"; fi
}

# hex of the 'Message data:' dump of 'openssl ts -query|-reply ... -text' (BIO_dump rows '    0000 - 59 d3 ... f4 60
# <ascii>'); OpenSSL 1.1 drops trailing 0x00/0x20 bytes and prints '    0020 - <SPACES/NULS>': those bytes come back as
# '??' each, for imprint_matches
imprint_of() {
  awk '
    function hex2dec(h,   i, v) {
      v = 0
      h = tolower(h)
      for (i = 1; i <= length(h); i++) v = v * 16 + index("0123456789abcdef", substr(h, i, 1)) - 1
      return v
    }
    /^Message data:/ { on = 1; next }
    on && /^[ \t]+[0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F] - / {
      line = $0
      sub(/^[ \t]+/, "", line)
      off = substr(line, 1, 4)
      rest = substr(line, 8)
      if (rest ~ /^<SPACES\/NULS>/) {
        total = hex2dec(off)
        for (i = length(hex) / 2; i < total; i++) hex = hex "??"
        next
      }
      rest = substr(rest, 1, 47)
      gsub(/[^0-9a-fA-F]/, "", rest)
      hex = hex tolower(rest)
      next
    }
    on { on = 0 }
    END { print hex }'
}

# imprint_matches <parsed hex, '??' = a dropped trailing byte> <sha256 hex>: equal, a '??' standing for 00 or 20
imprint_matches() {
  local got="$1" want="$2" i a b
  [ -n "$want" ] && [ "${#got}" -eq "${#want}" ] || return 1
  for ((i = 0; i < ${#want}; i += 2)); do
    a="${got:i:2}"
    b="${want:i:2}"
    if [ "$a" = "??" ]; then
      [ "$b" = "00" ] || [ "$b" = "20" ] || return 1
    elif [ "$a" != "$b" ]; then
      return 1
    fi
  done
  return 0
}

field_of() {   # field_of <name>: the value of the first line '<name>: value' on stdin
  sed -n "s/^$1: //p" | head -n 1
}

selftest() {
  local fails=0 want3 full trunc got
  want3="a3aa341bf45db96834f60325efb8eef10db3c357e4a6f42560c3f68213462000"
  full="$(cat <<'EOF'
Status info:
Status: Granted.
Status description: unspecified
Failure info: unspecified

TST info:
Version: 1
Policy OID: 2.16.840.1.114412.7.1
Hash Algorithm: sha256
Message data:
    0000 - a3 aa 34 1b f4 5d b9 68-34 f6 03 25 ef b8 ee f1   ..4..].h4..%....
    0010 - 0d b3 c3 57 e4 a6 f4 25-60 c3 f6 82 13 46 20 00   ...W...%.....F .
Serial number: 0xD7E8BAB85F98FD8626B2716439A90C4C
Time stamp: Nov 25 21:20:52 2026 GMT
Accuracy: unspecified
Ordering: no
Nonce: 0x729D3415DF794F6F
TSA: unspecified
Extensions:
EOF
)"
  trunc="$(cat <<'EOF'
Version: 1
Hash Algorithm: sha256
Message data:
    0000 - a3 aa 34 1b f4 5d b9 68-34 f6 03 25 ef b8 ee f1   ..4..].h4..%....
    0010 - 0d b3 c3 57 e4 a6 f4 25-60 c3 f6 82 13 46         ...W...%.....F
    0020 - <SPACES/NULS>
Policy OID: unspecified
Nonce: 0x729D3415DF794F6F
Certificate required: yes
Extensions:
EOF
)"
  check() { if [ "$2" = 0 ]; then echo "PASS $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }
  got="$(printf '%s\n' "$full" | imprint_of)"
  [ "$got" = "$want3" ]; check "imprint of a full dump (OpenSSL 3)" $?
  imprint_matches "$got" "$want3"; check "full dump matches its SHA-256" $?
  got="$(printf '%s\n' "$trunc" | imprint_of)"
  [ "$got" = "${want3:0:60}????" ]; check "imprint of a dump with <SPACES/NULS> (OpenSSL 1.1)" $?
  imprint_matches "$got" "$want3"; check "truncated dump matches a SHA-256 ending in 20 00" $?
  ! imprint_matches "$got" "${want3:0:60}2041"; check "truncated bytes other than 00 or 20 do not match" $?
  ! imprint_matches "${want3:0:62}01" "$want3"; check "a different last byte does not match" $?
  ! imprint_matches "${want3:0:62}" "$want3"; check "a shorter imprint does not match" $?
  ! imprint_matches "" ""; check "an empty imprint never matches" $?
  [ "$(printf '%s\n' "$full" | field_of Status)" = "Granted." ]; check "status field" $?
  [ "$(printf '%s\n' "$full" | field_of Nonce)" = "$(printf '%s\n' "$trunc" | field_of Nonce)" ]; check "nonce field" $?
  [ "$(printf '%s\n' "$full" | field_of 'Time stamp')" = "Nov 25 21:20:52 2026 GMT" ]; check "time field" $?
  [ "$(printf '%s\n' "$full" | field_of 'Hash Algorithm')" = "sha256" ]; check "hash algorithm field" $?
  [ -z "$(printf 'Status info:\nStatus: Rejection.\n' | imprint_of)" ]; check "a rejection has no imprint" $?
  if [ "$fails" = 0 ]; then echo "XSTAMP SELFTEST ALL PASSED"; return 0; fi
  echo "XSTAMP SELFTEST FAILED: $fails check(s)"
  return 1
}

if [ "${1:-}" = "--selftest" ]; then
  selftest
  exit $?
fi
if [ "$#" -ne 1 ] || [ -z "$1" ]; then
  say "[!] usage: bash xscripts/xstamp.sh <registration folder> (or --selftest)"
  exit 1
fi
if [ ! -d "$1" ]; then
  say "[!] $1 is not a folder"
  exit 1
fi
REG="$(cd "$1" && pwd)" || exit 1
cd "$REG" || exit 1
if [ ! -f SHA256SUMS ]; then
  say "[!] $REG/SHA256SUMS not found: not a finished registration (python xscripts/xfreeze.py writes it last)"
  exit 1
fi
if [ -e SHA256SUMS.tsr ]; then
  say "[!] $REG/SHA256SUMS.tsr exists already: this registration is stamped (openssl ts -reply -in SHA256SUMS.tsr -text)"
  exit 1
fi
for tool in openssl curl sha256sum awk sed; do
  command -v "$tool" > /dev/null 2>&1 || { say "[!] $tool not found"; exit 1; }
done
trap cleanup EXIT

want="$(sha256sum SHA256SUMS | awk '{print tolower($1)}')"
[ "${#want}" -eq 64 ] || fail "sha256sum SHA256SUMS gave '$want'"
say "registration $REG"
say "SHA256SUMS sha256 $want"

# 1. the query: only the hash, a nonce and the certificate request
if [ -e SHA256SUMS.tsq ]; then
  qtext="$(openssl ts -query -in SHA256SUMS.tsq -text 2>/dev/null)" || fail "SHA256SUMS.tsq exists but openssl cannot read it: move it aside"
  imprint_matches "$(printf '%s\n' "$qtext" | imprint_of)" "$want" \
    || fail "SHA256SUMS.tsq exists but does not hold the SHA-256 of SHA256SUMS: move it aside"
  say "reusing SHA256SUMS.tsq of an earlier attempt (it holds this hash)"
else
  qpart="SHA256SUMS.tsq.part$$"
  openssl ts -query -data SHA256SUMS -sha256 -cert -out "$qpart" || fail "openssl ts -query failed"
  [ -s "$qpart" ] || fail "openssl ts -query wrote no query"
  [ -e SHA256SUMS.tsq ] && fail "SHA256SUMS.tsq appeared meanwhile (another run?)"
  mv "$qpart" SHA256SUMS.tsq || fail "could not rename $qpart to SHA256SUMS.tsq"
  qpart=""
  qtext="$(openssl ts -query -in SHA256SUMS.tsq -text 2>/dev/null)" || fail "openssl cannot read the new SHA256SUMS.tsq"
fi
qnonce="$(printf '%s\n' "$qtext" | field_of Nonce)"

# 2. the reply, under a temporary name until it passes the checks
part="SHA256SUMS.tsr.part$$"
say "asking $TSA_URL for a time stamp of that hash"
curl -sS --max-time 60 -H 'Content-Type: application/timestamp-query' --data-binary @SHA256SUMS.tsq -o "$part" "$TSA_URL" \
  || fail "curl could not get a reply from $TSA_URL"
[ -s "$part" ] || fail "empty reply from $TSA_URL"
text="$(openssl ts -reply -in "$part" -text 2>/dev/null)" \
  || reject "openssl cannot read the reply as an RFC 3161 time-stamp response"
printf '%s\n' "$text" | grep -E '^(Status|Policy OID|Hash Algorithm|Serial number|Time stamp|Nonce|TSA):' \
  | while IFS= read -r line; do say "  $line"; done
status="$(printf '%s\n' "$text" | field_of Status)"
case "$status" in
  Granted*) ;;
  *) reject "the authority did not grant the time stamp (Status: ${status:-none})" ;;
esac
algo="$(printf '%s\n' "$text" | field_of 'Hash Algorithm')"
[ "$algo" = "sha256" ] || reject "the reply's hash algorithm is '${algo:-none}', not sha256"
got="$(printf '%s\n' "$text" | imprint_of)"
imprint_matches "$got" "$want" || reject "the reply's message imprint ${got:-none} is not the SHA-256 of SHA256SUMS ($want)"
say "message imprint = sha256sum SHA256SUMS: ok"
rnonce="$(printf '%s\n' "$text" | field_of Nonce)"
case "$qnonce" in
  0x*) [ "$rnonce" = "$qnonce" ] || reject "the reply's nonce ${rnonce:-none} is not the query's nonce $qnonce"
       say "nonce = the query's nonce: ok" ;;
  *) say "the query has no nonce; nonce check skipped" ;;
esac
when="$(printf '%s\n' "$text" | field_of 'Time stamp')"

# 3. publish without replacing a file (ln fails on an existing name; mv only where hard links fail for another reason)
[ -e SHA256SUMS.tsr ] && reject "SHA256SUMS.tsr appeared meanwhile (another run?)"
if ln "$part" SHA256SUMS.tsr 2> /dev/null; then
  rm -f "$part"
elif [ -e SHA256SUMS.tsr ]; then
  reject "SHA256SUMS.tsr appeared meanwhile (another run?)"
else
  mv "$part" SHA256SUMS.tsr || fail "could not rename $part to SHA256SUMS.tsr"
fi
part=""
say "stamped: $REG/SHA256SUMS.tsr, time $when, imprint = SHA-256 of SHA256SUMS $want"
say "keep SHA256SUMS, SHA256SUMS.tsq and SHA256SUMS.tsr together with the folder (download it with the results);"
say "a full check of the token chain, e.g. on the laptop: openssl ts -verify -queryfile SHA256SUMS.tsq -in SHA256SUMS.tsr -CAfile <DigiCert root and time-stamping CA>"
exit 0
