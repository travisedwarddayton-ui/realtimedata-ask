#!/usr/bin/env bash
# Install realtimedata-ask as a persistent systemd unit.
#
# READ THIS BEFORE RUNNING
# `systemctl daemon-reload` re-applies device cgroup policy and REVOKES --gpus
# from already running docker containers. On this box `hhem-gate` holds a GPU
# and is live behind Apostles. The reload therefore has to be paired with a
# restart of that container, which is why this is a deliberate script and not
# something the service install does quietly.
#
# Until this is run, the service can be supervised without any reload at all:
#   sudo systemd-run --unit=realtimedata-ask --uid=deathstar \
#     --working-directory=/mnt/projects/dev/realtimedata-ask \
#     --property=EnvironmentFile=/home/deathstar/.config/realtimedata-ask/env \
#     --property=Restart=always \
#     /mnt/projects/dev/realtimedata-ask/.venv/bin/uvicorn app.main:app \
#     --host 127.0.0.1 --port 8145
# A transient unit survives this shell but not a reboot.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE=/home/deathstar/.config/realtimedata-ask/env

if [ ! -f "$ENV_FILE" ]; then
  echo "missing $ENV_FILE. Run scripts/make_env.sh first." >&2
  exit 1
fi

GPU_CONTAINERS=$(sudo docker ps -q 2>/dev/null | while read -r c; do
  if sudo docker inspect -f '{{range .HostConfig.DeviceRequests}}{{.Capabilities}}{{end}}' "$c" \
     2>/dev/null | grep -q gpu; then
    sudo docker inspect -f '{{.Name}}' "$c" | tr -d /
  fi
done)

if [ -n "$GPU_CONTAINERS" ]; then
  echo "GPU attached containers that WILL lose their GPU on daemon-reload:"
  echo "$GPU_CONTAINERS" | sed 's/^/  /'
  echo
  read -r -p "Restart these after the reload and continue? [y/N] " ok
  [ "$ok" = "y" ] || { echo "aborted"; exit 1; }
fi

sudo install -m 0644 "$HERE/realtimedata-ask.service" /etc/systemd/system/
sudo systemctl daemon-reload

for c in $GPU_CONTAINERS; do
  echo "restarting $c to restore its GPU"
  sudo docker restart "$c"
done

sudo systemctl enable --now realtimedata-ask.service
sudo systemctl --no-pager status realtimedata-ask.service | head -12
