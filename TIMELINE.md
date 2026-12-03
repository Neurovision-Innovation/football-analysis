# Football timeline v2

The loader in `src/timeline.js` validates the application format. Source time is in milliseconds. Use `source.offset` to map local video time zero to the source timeline. The featured demo's additional time maps are used only with its supplied sample videos.

## Core layout

- `schema: "neurovision.football-timeline"`, `version: 2`, `title`, `source.size: [width,height]`, `pitch: [length,width]`, `teams`, `actors`, and `segments`.
- Segments have a unique ID, title, source interval `[start,end)`, ordered `frames` and `cues`. They may overlap. Frame time is `t`; a new `shot` breaks interpolation.
- Frame data contains an actor-ID keyed `players` object and optional `ball`. `image` is pixels and `pitch` is metres. Player `speed` is nullable km/h. Unavailable positions are null or absent. Never assign trusted shirt numbers based on sequential tracker IDs.
- The optional `footprint` is a polygon in pitch metres. For a calibrated frame, `projection.image` and `projection.pitch` are row-major 3×3 matrices mapping pitch to source and source to pitch.
- Cue kinds include `attack`, `defence`, `buildup`, `recovery`, `transition`, `pass`, `lane`, `space`, `hole`, `highlight`, `tag`, `ball`, and `phase`. Cues have `id`, `kind`, `label`, `start`, `end`, optional `note`, `geometry` and `keyframes`. Polygon vertices are ordered. A point may be an XY pair or an actor anchor such as `{"actor":"player-7"}`. Unresolvable anchors suppress the mark. A confirmed pass is solid and a suggested lane is dashed.
- A keyframe has `t` and `geometry`. Interpolating a drawing uses equal vertex counts in the relevant view. Actor positions and the ball use short intervals and respect declared shot boundaries.

Example cue:

```json
{
  "id": "inside-option",
  "kind": "lane",
  "label": "Inside option",
  "start": 14000,
  "end": 16200,
  "geometry": {
    "image": [[706,412],[941,360]],
    "pitch": [[52,32],[68,24]]
  }
}
```
