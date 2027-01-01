#!/usr/bin/env bash
# Install the extracted bundle for the current user without sudo or a network connection.
set -euo pipefail
umask 022
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
root="${XDG_DATA_HOME:-$HOME/.local/share}"
bin="${HOME}/.local/bin"
app="$root/road-review"
menu="$root/applications"
case "$root" in /*) ;; *) echo "XDG_DATA_HOME must be an absolute path" >&2; exit 1;; esac
if [[ "$root" =~ [[:cntrl:]] || "$root" == *'"'* || "$root" == *'%'* || "$root" == *'\'* || "$root" == *'$'* || "$root" == *'`'* ]]; then
    echo "Choose a desktop data directory without control characters, shell escapes, quotes or percent signs." >&2
    exit 1
fi
if [[ ! -x "$here/RoadReview" || ! -r "$here/MANIFEST.sha256" ]]; then
    echo 'Extract the complete archive before installation.' >&2
    exit 1
fi
(cd "$here" && sha256sum --quiet --check MANIFEST.sha256)
"$here/RoadReview" package-test
id="$(sha256sum "$here/MANIFEST.sha256" | cut -c1-14)"
path="$app/$id"
mkdir -p -- "$app" "$menu" "$bin"
link="$bin/road-review"
if [[ -e "$link" || -L "$link" ]]; then
    if [[ ! -L "$link" || "$(readlink "$link")" != "$app/"*"/RoadReview" ]]; then
        echo "Cannot replace unrelated command $link" >&2
        exit 1
    fi
fi
if [[ ! -d "$path" ]]; then
    work="$(mktemp -d "$app/.install.XXXXXXXX")"
    cp -a -- "$here/." "$work/"
    (cd "$work" && sha256sum --quiet --check MANIFEST.sha256)
    mv -T -- "$work" "$path"
fi
(cd "$path" && sha256sum --quiet --check MANIFEST.sha256)
"$path/RoadReview" package-test >/dev/null
ln -sfnT -- "$path/RoadReview" "$link"
for mode in gui tui; do
    title='Road review'
    term=false
    if [[ "$mode" == tui ]]; then
        title='Road review terminal'
        term=true
    fi
    cat > "$menu/road-review-$mode.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=$title
Comment=Explore simulated road decisions offline
Exec="$path/RoadReview" $mode
Icon=$path/road-review.png
Terminal=$term
Categories=Education;Science;
StartupNotify=false
DESKTOP
done
printf 'Installed. Start Road review from Applications or run "%s" tui\n' "$link"
