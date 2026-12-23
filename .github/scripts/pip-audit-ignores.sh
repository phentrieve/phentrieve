#!/bin/sh
# Print the pip-audit --ignore-vuln flags for the entries in pip-audit-ignores.txt.
# Entries past their review date are reported on stderr; with --strict they are also
# left out, so pip-audit fails on them until someone reviews the entry.
# Usage: pip-audit-ignores.sh [--strict] [ignore-file]
set -eu

strict=0
if [ "${1:-}" = "--strict" ]; then
    strict=1
    shift
fi
file="${1:-$(dirname "$0")/../pip-audit-ignores.txt}"

awk -v today="$(date -u +%Y-%m-%d)" -v strict="$strict" '
    /^[[:space:]]*(#|$)/ { next }
    $2 !~ /^[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]$/ {
        print "::error::" $1 ": missing review date in pip-audit-ignores.txt" > "/dev/stderr"
        exit 1
    }
    $2 < today {
        print "::warning::" $1 ": accepted-risk review was due on " $2 > "/dev/stderr"
        if (strict) next
    }
    { print "--ignore-vuln " $1 }
' "$file"
