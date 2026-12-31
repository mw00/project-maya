#!/bin/sh
# SPDX-License-Identifier: MIT
cd "$(dirname "$0")" || exit 1
case "${1:-}" in
  setup|launch|wizard|paths|serve|install|update|bundle) exec ./maya.sh "$@" ;;
  *) exec ./maya.sh setup "$@" ;;
esac
