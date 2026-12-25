#!/usr/bin/env bash
set -euo pipefail
python -m xmorl.replay
node xmorl/movie.cjs
ffmpeg -v error -y -ss 1 -i media/X-MORL-Flight.mp4 -t 14 -filter_complex "[0:v]trim=duration=14,fps=5,setpts=0.5*PTS,scale=560:350:flags=lanczos,split[x][y];[x]palettegen=max_colors=96[p];[y][p]paletteuse=dither=none" -loop 0 media/preview.gif
ffmpeg -v error -y -i media/X-MORL-Flight.mp4 -vf scale=1280:800 -an -c:v libx264 -crf 24 -pix_fmt yuv420p -threads 4 -movflags +faststart media/web.mp4
mv media/web.mp4 media/X-MORL-Flight.mp4
