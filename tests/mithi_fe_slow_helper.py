# Test helper for mithi_fe_pool_timeout_test: a front end that answers every request after 1.2 s, with an error.
import json
import sys
import time

print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    time.sleep(1.2)
    print(json.dumps({"id": req["id"], "error": "slow answer"}), flush=True)
