#!/usr/bin/env bash
set -euo pipefail

repo=GurievaAnna/hackathon-atom-ai
release=v0.3.0-submission
name=plodomer
port=${PLODOMER_PORT:-8000}
state=${PLODOMER_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/plodomer}
mode=${1:-install}

die() { printf '%s\n' "$*" >&2; exit 1; }
usage() {
    printf '%s\n' 'bash deploy.sh [install [TAG]]' 'bash deploy.sh weights TAG' \
        'bash deploy.sh weights /path/best.pt [/path/detector.json]'
}
case "$mode" in
    install) (( $# <= 2 )) || die "$(usage)"; release=${2:-$release} ;;
    weights) (( $# >= 2 && $# <= 3 )) || die "$(usage)" ;;
    -h|--help) usage; exit 0 ;;
    *) die "$(usage)" ;;
esac
valid_tag() { [[ $1 =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.-]+)?$ ]]; }
valid_tag "$release" || die "Некорректный тег: $release"
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 )) || die "Некорректный TCP-порт: $port"
docker info >/dev/null || die 'Нужен доступ к запущенному Docker Engine.'
mkdir -p -- "$state/models/versions"
state=$(cd -- "$state" && pwd -P)
models="$state/models"
exec 9>"$state/deploy.lock"
flock -n 9 || die 'Уже идёт установка или замена весов.'
work=$(mktemp -d "$state/.deploy.XXXXXXXX")
attempt=${work##*/}
previous=$(readlink "$models/current" || true)
old_id=
rollback=0

activate() {
    ln -s -- "$1" "$work/current.next"
    mv -Tf -- "$work/current.next" "$models/current"
}
finish() {
    local code=$?
    trap - EXIT INT TERM
    set +e
    if (( code != 0 && rollback )); then
        if [[ -n $previous ]]; then activate "$previous"; else rm -f -- "$models/current"; fi
        if [[ $mode == install ]]; then
            if [[ $(docker inspect -f '{{index .Config.Labels "io.plodomer.attempt"}}' "$name" 2>/dev/null) == "$attempt" ]]; then
                docker rm -f "$name" >/dev/null
            fi
            if [[ -n $old_id ]]; then
                if [[ $(docker inspect -f '{{.Name}}' "$old_id") != "/$name" ]]; then
                    docker rename "$old_id" "$name"
                fi
                docker start "$name" >/dev/null
            fi
        elif [[ -n $old_id ]]; then
            docker restart "$old_id" >/dev/null
        fi
    fi
    rm -rf -- "$work"
    exit "$code"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
download() { curl -fsSL --retry 3 --connect-timeout 15 "$1" -o "$2"; }
if docker container inspect "$name" >/dev/null 2>&1; then
    owner=$(docker inspect -f '{{index .Config.Labels "io.plodomer.home"}}' "$name")
    [[ $owner == "$state" ]] || die "Имя контейнера $name уже занято другой установкой."
    old_id=$(docker inspect -f '{{.Id}}' "$name")
fi

stage="$work/candidate"
mkdir -p "$stage/weights"
verify=(--verify-hash)
if [[ $mode == install ]]; then
    source_dir=${PLODOMER_SOURCE:-}
    if [[ -z $source_dir ]]; then
        download "https://codeload.github.com/$repo/tar.gz/refs/tags/$release" "$work/release.tar.gz"
        source_dir="$work/source"
        mkdir "$source_dir"
        tar -xzf "$work/release.tar.gz" --strip-components=1 -C "$source_dir"
    fi
    image="plodomer:$release"
    docker build -t "$image" "$source_dir"
    cp -- "$source_dir/weights/best.pt" "$stage/weights/best.pt"
    cp -- "$source_dir/detector.json" "$stage/source.json"
else
    [[ -n $old_id && -f $models/current/detector.json ]] || die 'Сначала выполните bash deploy.sh install.'
    image=$(docker inspect -f '{{.Image}}' "$old_id")
    if [[ -f $2 ]]; then
        cp -- "$2" "$stage/weights/best.pt"
        if (( $# == 3 )); then
            cp -- "$3" "$stage/source.json"
        else
            cp -- "$models/current/detector.json" "$stage/source.json"
            verify=()
        fi
    else
        valid_tag "$2" && (( $# == 2 )) || die 'Укажите тег релиза или путь к файлу весов.'
        url="https://raw.githubusercontent.com/$repo/$2"
        download "$url/weights/best.pt" "$stage/weights/best.pt"
        download "$url/detector.json" "$stage/source.json"
    fi
fi

# Проверяем файл и его восемь классов до переключения работающего сайта.
chmod 755 "$stage" "$stage/weights"
chmod 644 "$stage/source.json" "$stage/weights/best.pt"
docker run --rm --network none -v "$stage:/candidate:ro" \
    "$image" python scripts/deploy_model.py /candidate "${verify[@]}" > "$stage/detector.json"
rm -- "$stage/source.json"
chmod 644 "$stage/detector.json"
digest=$(sha256sum "$stage/detector.json")
slot="versions/${digest%% *}"
if [[ ! -d $models/$slot ]]; then mv -- "$stage" "$models/$slot"; fi
rollback=1
if [[ $mode == install && -n $old_id ]]; then
    docker rename "$old_id" "$name-prior-${attempt##*.}"
    docker stop "$old_id" >/dev/null
fi
activate "$slot"
if [[ $mode == install ]]; then
    docker run -d --name "$name" --restart unless-stopped -p "$port:8000" \
        --label "io.plodomer.home=$state" --label "io.plodomer.attempt=$attempt" \
        -v plodomer-scenes:/app/instance -v "$models:/models:ro" "$image" \
        python -m fruit_app --host 0.0.0.0 --port 8000 --config /models/current/detector.json >/dev/null
else
    docker restart "$name" >/dev/null
fi
for ((i=0; i<90; i++)); do
    status=$(docker inspect -f '{{.State.Status}} {{.State.Health.Status}}' "$name")
    [[ $status != 'running healthy' ]] || break
    [[ $status == 'running starting' ]] || break
    sleep 2
done
if [[ $status != 'running healthy' ]]; then
    docker logs --tail 30 "$name" >&2
    die "Сайт не прошёл проверку запуска: $status"
fi
rollback=0
if [[ $mode == install && -n $old_id ]]; then docker rm "$old_id" >/dev/null; fi
printf 'Сайт готов. Опубликованный порт: %s\n' "$(docker port "$name" 8000/tcp)"
