export HOME=/root
export USER=root
export HOSTNAME=starry
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

cd /root || cd /
if [ -x /root/akars ]; then
    exec /root/akars /root/yolov8n_tennis_v4.cvimodel --motor /dev/ttyS1 --arm /dev/ttyS2
fi

cat > /tmp/starry-shrc <<'EOF'
export PS1='${USER}@${HOSTNAME}:${PWD} # '
EOF
export ENV=/tmp/starry-shrc
exec /bin/sh -l -i
