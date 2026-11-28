1. prepare screenshots we use to generate videos:

- LLM: lists 20 old nostalgic movies in public domain
- using youtube-dl: download clips from old movies (have it search youtube and pull the vids down, or straight up extract the keyframes through the api)
- script downloads and organises keyframes locally: /movies/[movie]/list of keyframes with ID as name + description.md (movie description + decription of each keyframe. Used at LLM context when picking frames)

2. Video gen pipeline

- based on prompt, LLM picks screenshots.
- image -> Video model to generate video
- stitch together
- overlay audio?

3. Harness for evaluation

- ???
