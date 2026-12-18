#!/usr/bin/env bash
# Run this AFTER a GPU test crashes/reboots the box. It gathers everything that survives
# a hard reset: the test-log breadcrumb, the pre-crash dmesg snapshot, and the kernel
# log from the PREVIOUS boot (where the faulting dispatch is named).
set -u
LOGDIR=$HOME/dumps/logs

echo "### which step was running:"
cat "$LOGDIR/phase45.current" 2>/dev/null || echo "(no marker)"

echo
echo "### tail of the newest test log:"
newest=$(ls -t "$LOGDIR"/phase45-*.log 2>/dev/null | head -1)
if [ -n "$newest" ]; then
    echo "($newest)"
    tail -n 100 "$newest"
else
    echo "(no log found)"
fi

echo
echo "### dmesg snapshot taken by the test script before GPU started:"
if [ -n "$newest" ] && [ -f "$newest.dmesg-before" ]; then
    tail -n 40 "$newest.dmesg-before"
fi

echo
echo "### kernel log, CURRENT boot:"
{ dmesg 2>/dev/null || sudo dmesg; } | grep -iE 'amdgpu|fault|Hardware Error|reset|ring' | tail -40

echo
echo "### kernel log, PREVIOUS boot (the crash — this is the important one):"
sudo journalctl -k -b -1 --no-pager 2>/dev/null \
    | grep -iE 'amdgpu|fault|Hardware Error|reset|ring|gpu' | tail -60