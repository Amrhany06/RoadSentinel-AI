# Video credits

Real footage used by the Fast Demo feeds. Both clips come from Wikimedia Commons. Neither was used in training.

| File | Original title | Author | License | Source |
|---|---|---|---|---|
| `real_crash.mp4` | EGM TEMMUZ 2022 Kaza 1.webm (Adana, Turkey, published August 2022) | Emniyet Genel Müdürlüğü Trafik Başkanlığı (Turkish traffic police) | Public domain (released by the author) | https://commons.wikimedia.org/wiki/File:EGM_TEMMUZ_2022_Kaza_1.webm |
| `normal_motorway.mp4` | Motorway A40 - on bridge above the traffic.webm (Dortmund, Germany) | Kathinka Engels, Sounds of Changes | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | https://commons.wikimedia.org/wiki/File:Motorway_A40_-_on_bridge_above_the_traffic.webm |

Changes: both were scaled to 480p, converted to H.264 MP4 and had their sound removed. `real_crash.mp4` is cut at
8.3 seconds to drop the closing text card. The app also shows copies of both with detection boxes and a score banner,
and `*_frame.jpg` and `precomputed/gradcam/` hold still frames and heatmaps made from them.
Licenses checked on Wikimedia Commons on 2026-12-22.

Photo credits are in [`gallery/CREDITS.md`](gallery/CREDITS.md).
