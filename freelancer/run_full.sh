#!/bin/sh
# The full pull (fetch_full.py): every software post, then reviews for Recruiter posts and their clients, then
# reviews for all other posts. Each step resumes where it stopped; a step that dies is restarted after 5 minutes.
#
#   DATA=data/freelancer nohup caffeinate -s -i sh freelancer/run_full.sh \
#       >> data/freelancer/full.log 2>&1 &
#
# caffeinate -s keeps the Mac awake only on mains power and with the lid open. Run nothing else against the
# API at the same time: the pulls share one rate limit.

cd "$(dirname "$0")/.." || exit 1
DATA=${DATA:-data/freelancer}

retry() {
    for i in $(seq 50); do
        "$@" && return 0
        rc=$?
        echo "$(date '+%F %T') exit $rc from: $*; restarting in 5 min ($i/50)"
        sleep 300
    done
    return 1
}

retry python3 -u freelancer/fetch_full.py posts --data "$DATA" --pause 1.5
retry python3 -u freelancer/fetch_full.py reviews --data "$DATA" --pause 1.5
retry python3 -u freelancer/fetch_full.py reviews --all --data "$DATA" --pause 1.5
echo "$(date '+%F %T') full pull done"
