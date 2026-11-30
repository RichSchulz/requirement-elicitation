#!/bin/sh
# Score contractibility for every set, one after another (they share one Claude
# login), and fetch the freelancer panel's job texts before scoring them.
# Every step resumes where it stopped; a step that fails (network gone, usage
# limit, a crash) is started again after five minutes.
#
#   nohup caffeinate -s -i sh freelancer/run_contract.sh \
#       >> data/freelancer/contract.log 2>&1 &
#
# caffeinate -s keeps the Mac awake only on mains power and with the lid open.

cd "$(dirname "$0")/.." || exit 1
W=${WORKERS:-6}

retry() {
    for i in $(seq 50); do
        "$@" && return 0
        rc=$?  # before $(date) resets it
        echo "$(date '+%F %T') exit $rc from: $*; restarting in 5 min ($i/50)"
        sleep 300
    done
    return 1
}

retry python3 -u freelancer/score_contract.py --set monthly --retest 300 --workers $W
retry python3 -u freelancer/score_contract.py --set clients --workers $W
while pgrep -f fetch_job_texts.py >/dev/null; do sleep 60; done  # a fetch started by hand
retry python3 -u freelancer/fetch_job_texts.py --pause 2
retry python3 -u freelancer/score_contract.py --set freelancers --workers $W
echo "$(date '+%F %T') contract chain done"
