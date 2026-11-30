#!/bin/sh
# Run the remaining API pulls one after another; they share one rate limit.
# Every step resumes where it stopped, so a step that dies (network gone for
# hours, a crash) is simply started again after five minutes.
#
#   nohup caffeinate -s -i sh freelancer/run_pulls.sh [PID to wait for] \
#       >> data/freelancer/pull.log 2>&1 &
#
# caffeinate -s keeps the Mac awake only on mains power and with the lid open.

cd "$(dirname "$0")/.." || exit 1
M=data/freelancer/monthly

retry() {
    for i in $(seq 50); do
        "$@" && return 0
        rc=$?  # before $(date) resets it
        echo "$(date '+%F %T') exit $rc from: $*; restarting in 5 min ($i/50)"
        sleep 300
    done
    return 1
}

if [ -n "$1" ]; then  # a pull still running from an earlier chain
    echo "$(date '+%F %T') waiting for pid $1"
    while kill -0 "$1" 2>/dev/null; do sleep 60; done
fi

retry python3 -u freelancer/fetch_freelancers.py --per-group 600 --pause 3
retry python3 -u freelancer/fetch_reviews.py --panel clients --pause 3
retry python3 -u freelancer/fetch_reviews.py --panel freelancers --pause 3
retry python3 -u freelancer/fetch_bids.py --data $M --all-posts --per-month 150 --workers 1 --pause 3
echo "$(date '+%F %T') all pulls done"
