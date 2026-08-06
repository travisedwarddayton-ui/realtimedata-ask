#!/usr/bin/env bash
# Create the service environment file. Idempotent: an existing file keeps its
# salt, because regenerating the salt would silently reset every rate limit
# bucket and orphan the ip_hash values already written to the lakehouse.
set -euo pipefail

DIR=/home/deathstar/.config/realtimedata-ask
FILE="$DIR/env"
mkdir -p "$DIR"

if [ -f "$FILE" ]; then
  echo "$FILE exists, leaving it alone"
  exit 0
fi

SALT=$(head -c 32 /dev/urandom | base64 | tr -d '=+/' | cut -c1-40)

cat > "$FILE" <<EOF
# realtimedata-ask service environment. NOT in git.
ASK_LLM_BASE_URL=http://127.0.0.1:8000/v1
ASK_LLM_MODEL=qwen3-30b
ASK_HOST=127.0.0.1
ASK_PORT=8145
ASK_ALLOWED_ORIGINS=https://realtimedata.ai,https://www.realtimedata.ai,https://realtimedata-ai.web.app
ASK_LAKEHOUSE_URI=/mnt/projects/Deathstar-Lakehouse/lance/RealtimeData
ASK_SITE_DIR=/mnt/projects/dev/realtimedata-site/public
ASK_PERSIST=1

# Salted so a raw visitor IP is never stored. Changing this resets rate limits.
ASK_IP_SALT=$SALT

# Email delivery of the brief is OFF until the Proton Bridge account is wired.
ASK_EMAIL=0
ASK_SMTP_HOST=127.0.0.1
ASK_SMTP_PORT=1025
ASK_MAIL_FROM=travis.dayton@realtimedata.ai
ASK_MAIL_BCC=travis.dayton@realtimedata.ai
ASK_STUDIO_EMAIL=travis.dayton@realtimedata.ai

# Capacity guards in front of one 4090.
ASK_MAX_CONCURRENCY=4
ASK_RATE_TURNS=25
ASK_RATE_SESSIONS=5
ASK_RATE_WINDOW_S=600
EOF

chmod 600 "$FILE"
echo "wrote $FILE"
