IDEA: old scenes from old nostalgic movies where we place the product or whatever the prompt talk about, into a fake generated scene.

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

- pipeline planning step: concepts before generating videos
- research how to evaluate good vs bad videos
- idea 1: render videos in really low quality, and give maybe 10 variants to an "evaluator" llm so it can judge and improve
- idea 2: any other ideas guys???
