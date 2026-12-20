# Faintline explorer

A 3D page for exploring what the world model found. React, Three.js and Vite. It only needs static files, so any web host will do.

```bash
npm install
npm run dev      # http://127.0.0.1:5183
npm run build    # static site in dist/
```

It shows the full set of 3,573 detections if `public/data` exists, else the sample of 173 in `public/sample`, and says which.

## What is real and what is drawn

- **Real:** the TESS images, every signal landscape and number, the positions of the fields and planets, and 13 catalogued objects.
- **Simulated:** the test objects. They were added to the raw images, then found by the full blind search.
- **Illustration:** the background stars and the dust in the Kuiper belt.
- Only correct detections are shown. Misses are counted in "How good is this?", which uses all 5,600 objects tested.
- The 10 real objects in Sector 19 lie in images the model trained on. The page says so for each one.
- Search is a fixed set of rules ([`src/lib/search.ts`](src/lib/search.ts)), not a language model.

## Controls

| Do this | To |
|---|---|
| Drag, scroll | Turn and zoom |
| Click a dot or a result | Open its evidence |
| Left, right arrow | Previous or next result |
| Space | Play or pause |
| Escape | Go back |

## The signal landscape

Height is signal strength around the object after following its path. Each stack is stored as 20 slices of time whose sum is the map the search scored, so the replay ends on the real score. The white ring is the 6.5σ line.

To rebuild the data, see [docs/REPRODUCE.md](../docs/REPRODUCE.md#data-for-the-explorer).
