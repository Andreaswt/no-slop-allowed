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

prep for hidden brief:

1 - audio/image only case
2 - empty brief/no product to promote
3 - abstract subjects, not products - i.e event
4 - run brief multiple teams, see variance|


tests:

Brief 1: 
URL: https://www.loogguitars.com
Small guitars with three strings, designed to be easier for children to learn on. They are sold as simple, approachable first instruments.

Brief 2:
URL: https://getrocketbook.com
A reusable notebook you write in with special pens, scan to the cloud with a phone app, then wipe clean with a damp cloth. It is aimed at people who take lots of handwritten notes and want less paper waste.



