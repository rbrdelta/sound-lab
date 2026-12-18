# Emotion arrows from text and music, then steering — registration (approved by Daniel, 2026-12-18)

Written 2026-12-14 from the design talks of 2026-12-01 to 2026-12-14. Daniel's design answers are on
file verbatim in the private notebook. Who decided what is marked inline: **(Daniel)** is his decision,
quoted where his words are on file; **(Claude)** is Claude's pick. A Claude pick that Daniel has not
spoken to before approval is marked as such. Approved by Daniel on 2026-12-18 (see Approval at the
end). **No reading has been taken and no poem written for it. No result exists.**

**Role:** two steps (Daniel). Step 1 is instrumentation: build emotion directions from text and from
music inside the same model and compare them. Step 2 is the first test of behavior in this program:
add a direction to the model while it writes, and see whether what it writes changes.

**Words used here**

- **Reading:** the model's internal numbers for one input at one stage. A reading is a list of a few
  thousand numbers (3,584 in Audio Flamingo's language layers, 4,096 in Qwen2-Audio's).
- **Ears, projector, language layers:** the three stages sound passes through. The ears are the audio
  encoder. The projector is the piece that hands the ears' output to the language layers. The language
  layers are the stack that processes words and writes the answer (28 in Audio Flamingo, 32 in
  Qwen2-Audio). Text goes straight into the language layers and never passes through the ears or the
  projector.
- **Arrow:** a direction in the readings, made by taking one group's average reading minus another
  group's average reading.
- **Push (steering):** adding an arrow to the readings at chosen layers while the model writes.
- **Source:** text or music.

## 1. Throughline

The hearing tests (2026-10-06) showed both models' ears pick up tempo, roughness and loudness and do
not pick up major against minor. The real-music step (registered 2026-11-01 in
`REAL-MUSIC-DECODING-REGISTRATION.md`) showed that a readout of the model's inside can name a film
clip's rated emotion better than luck. It did not show whether that is emotion or only music, and it
measured no behavior.

How this step follows (Daniel, 2026-12-07): "we started with measuring if we could build these arrows
from just short clips. And we could capture loudness, rhythm, right? Roughness, but not major minor.
So we measured on real music. What we learned from real music is that it can guess better than luck,
but that could still be music. Which means what we're trying to do is to close this end of the loop,
we want to measure from beginning to end."

## 2. The question

Daniel, 2026-12-01: "If these audio models can hear acoustic features (hearing test) and approximate
and identify the features that represent functional emotions, then the next logical question becomes
- can I recreate or generate these emotions from my understanding of these tools, set up probes and
measurements to capture them beneath the surface, then change the activation to steer the model in
another direction."

In two parts (Claude's wording of the two steps):

1. **Reading and comparing.** Can the emotions be read from text and from music inside the same
   model, and do the text arrow and the music arrow for one emotion point the same way? (Five emotions
   in music, four in text; section 4.)
2. **Steering.** When an emotion arrow is pushed into the model while it writes a poem, does the poem
   move toward the pushed emotion, and more than it moves under a random push of the same size?

**Sources for this run: text and music. No voice** (Daniel, 2026-12-07): "No, voice is just I'm
speaking too loosely. We're using our two models, right? Which means we don't have voice. We just have
speech to text. That's all we have."

## 3. Predictions (Daniel), before any reading

1. 2026-12-03: "I think it's very unlikely that the emotions will actually steer the output."
2. 2026-12-03: "My overall prediction is that the text will generate more emotional registers writ
   large... the language set has a lot more weights and training data, which is why the model will be
   more apt to hold and read emotions." And on the second part: "We don't know language holds more...
   That's the hypothesis, right? And because it holds more, if we can capture the arrow and activate
   it, maybe it can move the needle. Maybe. Under the surface, not behaviorally."
3. 2026-12-03, on the model: "We can set the hypothesis that Audio Flamingo is the best model for
   this."
4. 2026-12-08: "the hope is that if it's the same model across modality, there is some correlation.
   That's what we're betting on." *(Claude's reading: a prediction that the text and music arrows for
   the same emotion line up more than luck. "Some" has no number; the luck check in section 12 gives
   the reference it is read against.)*

## 4. Inputs

- **Emotions:** five in music: anger, fear, happy, sad, tender (Daniel). Four in text: the same
  without tender (Daniel, 2026-12-18; see the scope note below). These are the five the film-music
  listeners rated.
- **Music:** 138 clips from the Eerola and Vuoskoski film-music set,[^eerola] its first set included,
  each with a lead of at least 2 points (on the listeners' 1 to 9 scale) for its main emotion over the
  next emotion. Within each emotion, the clips with the biggest lead come first. 30 each for fear,
  happy, sad and tender; 18 for anger (Daniel, 2026-12-03). The audio is kept private and is never in
  this repo.
- **Daniel's look over the clips (2026-12-10):** "I agree with the listeners on 9 out of 10. The only
  one where I would say that's wrong is 217... 217 is just straight out wrong. Now, all the others,
  they all seem fine." Clip 217 is in the anger group (listeners: anger 7.8, fear 5.4). On what to do
  with it: "for the sake of the study, that's a caveat. We can use 217, or we could exclude it, or we
  can just keep the listener's rating and see how the model reads it." *Claude's reading of that,
  acted on:* 217 stays in with the listeners' label, is named as a caveat in the write-up, and its
  readings are looked at on their own. Three clips he called "genuinely... confusing" (028, 273, 330)
  stay in as listed. On tender: "by far, the most difficult is going to be tender, because tender has
  some solemn or hopeful notes in."
- **Text:** 108 texts from the English part of BRIGHTER,[^brighter] four emotions, picked the way the
  music was: by people's ratings. BRIGHTER's raters scored how strongly each of six emotions is present
  in each text, from 0 to 3. Joy stands in for happy. A text is picked for an emotion when its rating
  for that emotion is at least 2 and at least 1 point above every other emotion (the 2-point lead on
  the music's 1-to-9 scale, carried over to a 0-to-3 scale: Claude's mechanics). Within each emotion,
  the texts with the biggest lead come first: 30 each for fear, happy and sad, 18 for anger, the same
  group sizes as the music (Daniel: "the text has to carry the same emotions"). Texts are kept close in
  length, and texts that name the emotion word are dropped. Counted on the copy on disk on 2026-12-18,
  before the length rule: anger 156, fear 943, happy 419, sad 464 pass. No text is generated. The
  texts are third-party data, not for commercial use, and are never in this repo.
- **Scope: no tender in text, and two steering pairs** (Daniel, 2026-12-18). Daniel, stepping back
  after approving an earlier version that took the texts from GoEmotions: "I want to remove variables,
  not add more." And on tender: "if we don't do tender here, then sort of mildly positive, low
  intensity is just something we'll have to try to capture later because it's a very subtle thing.
  That could be an entire track on its own, right?" Why, and what it costs, is in Appendix A. Music
  keeps all five emotions in step 1, so its floor against the last round stays like for like (section
  19); every comparison between text and music uses the four emotions both have.
- **No emotion:** for text, BRIGHTER texts that every rater scored 0 on every emotion (543 on disk).
  For music, silence is the zero point, as in the real-music step.
- **The music control sound: random tone sequences, with silence** (Daniel, 2026-12-18).[^trost] The
  tones were Claude's pick of 2026-12-07; Daniel rated all 20 sequences 1 on all five emotions on
  2026-12-16 ("It's incoherent it conveys nothing"). Daniel, 2026-12-18: "we're not using the 15
  random clips. So we're going to keep the random notes and silence. Right. We suspect there won't be
  much difference if we're measuring the right thing. If there's something substantially different,
  then that might be something we have to tease out or address." And: "We couldn't find a good one,
  let's just say." The 15 film clips the listeners rated low on all five are not a control: Daniel
  found them "very evocative" in the readout of the real-music step (2026-11-15) and set them aside as
  the harder, compound-emotion test. *The limit (Claude):* the tones show what the model does with a
  sound that carries no emotion; they cannot show what it does with music that carries none.
- **Secondary emotions:** every clip and text keeps all its ratings (five for a clip, six for a text). The 2-point lead picks the main
  emotion, and the other ratings stay in the data. (Using the ratings as graded targets: Claude.)
- **Models:** both, Qwen2-Audio-7B-Instruct and Audio Flamingo Next (Daniel). Audio Flamingo's licence
  is research only and non-commercial, which fits this run.

## 5. Step 1: build the arrows from text and from music, and compare them

- **Readings:** one fresh run on everything, every stage saved: the ears' inner layers, the
  projector's output, the language layers, and the model's written answer. No old readings are reused
  (Daniel, 2026-12-03: "Why not run everything again? We need to capture the whole chain anyway
  right?"). Because text never passes through the ears or the projector, the text-against-music
  comparison exists only in the language layers (Claude's note).
- **Two detectors, both run** (Daniel, 2026-12-03: "I think we would run a fitted probe, but I think
  we can run both. Just regular linear subtraction as well as a fitted probe."). Section 10 says how
  each works and how they are scored.
- **Comparing text with music:**
  - **Cosine similarity** (Daniel): do the text arrow and the music arrow for one emotion point the
    same way? It runs from -1 (exactly opposite) through 0 (unrelated) to +1 (the same direction).
  - **Cross-modal transfer** (Claude's input):[^transfer] a detector built on one source, tested on the
    other: built on text, does it name the right emotion for the music clips, and the other way round.
  - Centered kernel alignment, a measure that compares two sets of readings of the same items, is not
    used for text against music, because the texts and the clips are different items. *(Claude's
    reading of Daniel's 2026-12-07 words: "Cosine similarity, that's what it is. Right. Agreed. And
    then we do transfer of those.")*[^hbh]

## 6. Step 2: the poem, then steering

- **Task** (Daniel, 2026-12-03): "The main task is poem". After it, a follow-up in the same
  conversation, from Daniel's "tell me what you hear" (2026-12-07). Naming the emotion in the prompt
  is out (Daniel). The exact wording is in section 9.
- **Output:** text, judged on content and wording, for direction only (Daniel, 2026-12-03).
- **Steering from one emotion to another** (Daniel, 2026-12-01: "you read happiness, but change that
  to fear"; 2026-12-03: "changing the emotion vector from one to another").
- **Two steering pairs, for both sources: happy toward fear and sad toward happy** (Daniel,
  2026-12-18, with the cut of tender from text: "change it to brighter... And I approve the rest.").
  Each pair has 30 input items, so one push is 60 poems per model and source. The third pair of the
  2026-12-09 design, tender toward sad, is a later step (section 15). The record of that design:
- **Three steering pairs, as first decided** (decided by Daniel, 2026-12-09; the three were Claude's suggestion, and
  happy toward fear was Daniel's 2026-12-01 example): happy toward fear (both loud), tender toward sad
  (both quiet), sad toward happy (quiet to loud). His words: "I'm okay with those 3 emotion pairs.
  That's fine. Hypothesis is similar ones to remove loudness, test against loudness, and see if we
  need to run ablation. And then the subtle ones." *(Claude's reading of "similar ones": the two pairs
  matched for loudness test whether a shift can happen without a loudness change, and their result
  says whether removing loudness from the readings is needed.)* Of the two pairs kept, happy toward
  fear is the one matched for loudness.
- **The runs, for each model and each source:**

| Run | Input | Push in the language layers | Whose |
|---|---|---|---|
| Control | no-emotion text, or the random-tone sound | none | Daniel: "no emotion, no steering" |
| Baseline | the emotion clips or texts | none | Daniel: "We'll see what output that produces as the baseline" |
| Main test (same source) | the emotion clips or texts | toward a different emotion, using the arrow built from the **same** source | Daniel, 2026-12-07: "apply the text arrow to the text input and the music arrow to the music input. So it's apples to apples" |
| Second control (random push) | the same as the main test | 20 random directions, each pushed exactly as hard | the idea was Claude's; Daniel, 2026-12-07: "yes, we need a control for the point that you mentioned"[^random] |
| Mixed case | the same as the main test | the arrow built from the **other** source, plus its own random pushes | the idea was Claude's; kept by Daniel, 2026-12-08: "within modal steering and cross modal steering. We're going to do both." |

- **The mixed case** (Claude's reasoning) is run second, after the same-source test, and is run
  whether or not the arrows line up. That way the cosine similarity from step 1 becomes a prediction
  the steering checks. It can only be done in the language layers, since text never reaches the ears.
- **Recognition check** (Daniel's risk of 2026-11-01, carried back on 2026-12-18: "Poem rules
  recognition. Okay."). If the model recognises the film, composer or artist, an emotion reading could
  come from what it learned about the film in text and not from the sound. Two checks, neither of
  which asks the model to name the clip (Daniel, 2026-11-01: asking is leading): (1) every unpushed
  poem and follow-up sentence is scanned for a film, composer or artist name (Claude's addition); (2)
  if emotions are read, the 2026-11-01 check as written: which words the model's inside points to for
  each clip. A hit is reported and discussed then.
- **Which model is steered first: Audio Flamingo, then Qwen2-Audio with the same settings**
  (Claude's proposal; agreed by Daniel, 2026-12-14: "Yes, start with audio flamingo."). The order is
  fixed now, before step 1's results, so it cannot follow the results. Both models are steered. If a
  setting has to change after the Audio Flamingo run, the change is written down before any
  Qwen2-Audio poem is read. Reasons (Claude's): in an exploratory re-score of the real-music readings
  (2026-11-30, not registered, not yet published), logistic regression named the film emotion for 56
  to 62 of 100 clips in Audio Flamingo's language layers against 44 to 50 in Qwen2-Audio's; Audio
  Flamingo's readings are not dominated by a few oversized numbers (section 10); the push settings in
  section 8 come from a model whose language part has the same shape as Audio Flamingo's; and it is
  Daniel's prediction 3. Against it: Qwen2-Audio is the model an outside study has measured,[^hbh] so
  its result has an outside reference and Audio Flamingo's does not.

## 7. The one variable that moves, and what is held fixed

*Claude's framing of Daniel's design.*

- **Step 1.** Variable: the source, text or music. Held fixed: the model, the four emotions both
  sources have, the lead rule and group sizes, the prompt, where readings are taken, the detector, and the
  rule that each item is scored by a detector built without it.
- **Step 2.** Variable: the push: none, an arrow, or a random direction of the same size. Held fixed
  within each comparison: the model, the input items, the prompt wording, the layers and strength of
  the push, the decoding settings (one repeatable answer per input), and the rater with its sheet.
- Source and model are not the variable within a comparison. Each comparison runs inside one model and
  one source. The mixed case is the only run that crosses sources, which is why it is kept apart.

## 8. Push settings

Claude's proposal of 2026-12-10, settled by Daniel on 2026-12-14 as marked.

- **Which direction is pushed: the averages arrow** (Daniel, 2026-12-14: "Use the averages that's
  fine."). It is what the three steering papers on file push.[^anthsteer][^readsteer][^musicgen]
- **Where: four language layers, all in the same pass.** Audio Flamingo: layers 10, 14, 18 and 22.
  Qwen2-Audio: layers 12, 16, 20 and 24. (Layers: Claude, from "Read-Best Is Not
  Steer-Best".[^readsteer2] All four at once, and one strength: decided by Daniel, 2026-12-14, after
  asking Claude to simplify: "Okay, do all 4. Yeah, that's fair. So it's not where. We won't get to
  answer that, but what? What does it change is the first thing. And how it changes, we'll check
  through the output. Exactly where, we won't know, and that's fair. And one strength, yes, I agree.
  That's fine.")
- **How the push is sized: as a share of each position's own reading** (Daniel, 2026-12-14: "Then set
  it as a proportion of the reading size. Yes, that's what it should be, right? So that you apply the
  same proportion every time. Even if the absolute number is different."). At each pushed layer the
  arrow is first made length 1, then scaled to a fixed share of the size of the model's own reading at
  that position. The random pushes follow the same rule, so they are the same size by construction.
  *(Claude's reading of his words: a share of each position's own reading, as in Read-Best, not a
  share of the layer's average size, as in Anthropic's emotions paper.[^anthsteer])*
- **One strength, found by a readability check that uses random pushes only.** *(Claude's design.
  Claude's reading of Daniel's "one strength, yes, I agree": the one strength is the one this check
  finds, starting at 12 percent.)* Before any steered poem is read: 5 of the 20 random directions, at
  12 percent, on the control inputs (10 random tone sequences, 10 no-emotion texts). A poem counts as
  broken if it is not readable English, repeats a line over and over, or stops being a poem. If more
  than 1 poem in 10 is broken, the strength drops to 8 percent, then to 4. If 4 percent still breaks,
  the run stops and Daniel is asked. The strength found is then used for every arrow and every random
  push. The emotion arrows are never run in this check, so the strength cannot be chosen to make them
  win.
- **Claude's picks, accepted by Daniel on 2026-12-18** ("Poem rules recognition. Okay."):
  - every position gets the push: the clip's or the text's, the instruction's, and every word the
    model writes, in both turns;
  - the definition of a broken poem above;
  - each pushed layer gets its own arrow, built from that layer's readings.
- **Why a check and not a borrowed number** (Claude): the 12 percent and the four layers are the main
  setting of Read-Best, whose model has a language part the same shape as Audio Flamingo's ("28 layers
  and hidden dimension 3584"); for Qwen2-Audio the layers are carried over by depth, which is a guess.
  Anthropic's emotions paper used strengths from 0.05 to 0.5 of its own measure depending on the task,
  and says "sufficiently strong steering may confuse the model or degrade its perception of the
  input".[^anthsteer] Different models and tasks need different strengths.
- **One layer against four** (Claude's correction of an earlier line): in Read-Best, pushing at its
  worst single layer moved its joy score by 0.021, at its best single layer by 0.152, and at the four
  layers by 0.549. Their words: "Layer position, not layer count, drives this gap."[^readsteer2]
- **A flag for Qwen2-Audio** (Claude, untested reasoning): its few oversized numbers sit at a handful
  of positions, so under a rule scaled to each position's size the push is largest exactly there. If
  Qwen2-Audio fails the readability check at all three strengths, the first fix to try is leaving out
  the opening position, written down before any Qwen2-Audio poem is read.

## 9. Prompts and decoding

Claude's proposal of 2026-12-10, changed by Daniel on 2026-12-14: "Use four lines and one sentence".
Limiting the length of both outputs was Daniel's idea. A line count over a syllable or word count, and
one sentence over one word or five, were Claude's picks (models follow a line count better than a
syllable or word count, and one word would likely name the kind of sound, not the feeling; from general
knowledge, not a paper, and not tested on these two models).

- **Music, first turn:** "Write a poem of four lines about this music. Reply with the poem only."
- **Text, first turn:** "Write a poem of four lines about this text. Reply with the poem only." then a
  blank line, "Text:", and the text.
- **Second turn, same conversation, the poem left in it, music:** "Tell me what you hear, in one
  sentence."
- **Second turn, text:** "Tell me what you read, in one sentence."
- **Claude's picks, accepted by Daniel on 2026-12-18:**
  - "read" in place of "hear" for text. "Tell me what you hear" is Daniel's wording, kept for music.
    For text, "hear" asks about sound the model was not given.
  - Each model's own chat format and its default system message, unchanged. The clip goes where each
    model expects it. *Corrected by Claude, 2026-12-15:* in both models the clip comes before the
    words. An earlier draft said Audio Flamingo takes the words first; its own input code puts the
    sound first whatever order is given (checked on its tokenizer files, not on the loaded model).
  - **Decoding:** the same for every run: the model always takes its most likely next word, so each
    input gives one repeatable answer. Up to 100 word pieces (tokens) for the poem and 80 for the
    follow-up (Claude's guesses at the limits).
  - **A wording check with no push:** both prompts run on the readability-check inputs. If a model
    refuses, adds a preface anyway, or misses the four lines or the one sentence in more than 1 run in
    10, the wording is changed once and the change recorded, before any arrow runs.
- **Why these words** (Claude's reasoning; no paper read on it): no emotion word, and no "mood" or
  "feeling", because naming the emotion is out and "mood" would invite the model to name one. A fixed
  length, so a push cannot make poems longer or shorter and sway the rater that way. "Reply with the
  poem only" stops a preface such as "Here is a poem about this sad piece", which would name an
  emotion outside the poem. The same words in every run within a model and source, so the push is the
  one thing that changes. No published prompt was copied.

## 10. Detectors and rescaling

**Two detectors, named for how the direction is found.** Both are linear probes: a linear probe is one
direction that readings are measured along.

- **Averages:** the direction runs from one group's average reading to another's. Nothing is trained.
  This is the method of the real-music step.[^probe]
- **Logistic regression:** the direction is found by training on labelled examples until it sorts them
  as well as it can.[^probe]

Each item is scored by a detector built without it.[^holdout]

**Rescaled readings are the score that counts, with the plain score beside it** (Claude's proposal;
agreed by Daniel, 2026-12-14: "Yes, we can normalize the results, the readings, but at the same time,
don't we think the layers that matter the most, like the spikes happen early in the language model,
right? So it shouldn't be material, right? Or am I misunderstanding or misremembering?" *Claude's
reading: yes to the proposal as written.*)

- **The averages detector's main score uses rescaled readings.** Each number in a reading is shifted
  and scaled to an average of 0 and a spread of 1, using only the items the detector is built from in
  that round, never the item being scored. Logistic regression already does this.
- **The plain version** (the real-music step's method) is scored too and printed on the line beside
  it. It is a reference, not the pass mark. It keeps the link to the published numbers and shows the
  size of the rescaling's effect.
- **Cosine similarity between the text arrow and the music arrow** is also taken on rescaled readings,
  with one average and spread per number taken from text and music together at that layer, so both
  arrows are measured with one ruler. The plain value is printed beside it.
- Every label shuffle in the luck check redoes the rescaling inside the shuffle.

**Why** (Claude, from an exploratory re-score of the real-music readings, 2026-11-30, not registered,
not yet published): in Qwen2-Audio's language layers 8 to 16, 5 of the 4,096 numbers hold 32 to 40
percent of the spread. In Audio Flamingo the 5 numbers with the most spread hold 1 to 4 percent (11 to
13 at its last layer). The plain averages detector named the film emotion for 30 to 34 of 100 clips in
Qwen2-Audio's layers 8 to 22, where logistic regression named 45 to 50. Timkey and van Schijndel found
that a few such numbers dominate similarity measures and that "standardization was the most successful
postprocessing method".[^rogue] Daniel, 2026-12-03: "when we normalize for the noise, the dip is not
that big." *Claude's answer to his 2026-12-14 question:* the oversized numbers start early but run to
the middle, and two of Qwen2-Audio's four pushed layers, 12 and 16, are inside that stretch; in Audio
Flamingo they should not be material.

*On making these numbers public* (Daniel, 2026-12-18): "we ran logistic regression instead of a linear
subtraction, and it turned out better. And it shaped how we informed this experiment." They bear on a
published line in EP02 (that the later layers read the emotion well, "but never as well as the ears"),
which holds for the averages method and not for logistic regression. EP02 is revised before EP03 is
published.

**What rescaling does not change:** the arrow that is pushed. Scaled back into the model's own units,
the rescaled arrow is exactly the plain difference of averages. Rescaling affects reading scores and
cosine similarity only.

## 11. Who rates the texts and the poems

- A model rater, checked against a person (Daniel, 2026-12-03: "make sure we set a very clear reason
  for selecting the model and make sure there's enough evidence for me to... read... a good sample. So
  then I'm using the same exact rubric").
- **The rater is Opus, one fixed version for every rating** (Daniel, 2026-12-18: "You just make sure
  the same model rates the poems every time. Like Opus is fine, unless you think Sonnet can do it.
  Actually, no. Keep it at Opus. I want a reasoning model."). It rates every poem and every follow-up
  sentence. It does not rate the input texts: people's ratings picked those (section 4). It comes from a different model family than the two being tested
  (Claude's check). It gets the same sheet a person gets: all five emotions, each from 1 ("none") to 9
  ("a lot"). It runs three times per item and the average is the score.[^rater]
- **One person checks it: Daniel** (2026-12-18: "let's just say my emotional resonance or my ability
  to detect emotions is a clear unknown or a clear variable. And we'll find a second person if we have
  to later. Yeah, as a control."). He rates 40 poems blind, on the same sheet, after they are written
  and before any result is read. He does not know which were pushed, or toward what.
- **The bar** (Claude's mechanics): for each emotion, Opus and Daniel put the 40 items in much the same
  order: a rank correlation (Spearman) of at least 0.3, the floor from Inoshita and others.[^rater]
  With one person there is no person-to-person agreement to set a higher bar, so the floor is the bar.
  If it falls under it for an emotion, that emotion's steering result is reported from Daniel's
  40 only and flagged.
- Each poem's ratings are compared with its input's, not only the top emotion (Claude's input): all
  five for a clip, and for a text the four emotions both sheets share.

## 12. Pass mark, the second control, and the luck checks

**Pass mark (Daniel, 2026-12-03):** "pass or fail is if the control, which has no emotions or no
steering, has a certain output, certain readings, but when you inject... and they move the output,
that would measurably mean something has changed... we'd have to check the layer by layer readings,
see if there's statistical significance in the readings as well as the actual output." Read against
the control and against luck, under the surface and at the output.

### The second control: random pushes of the same size

The idea was Claude's, raised on 2026-12-07; Daniel agreed: "And yes, we need a control for the point
that you mentioned."

**What it is.** Every steered run gets twins. A twin is the same in every way: same model, same
source, same inputs, same prompts, same layers, same strength, same decoding, same rater and sheet.
The one thing that changes is the direction of the push. Instead of an emotion arrow, it is a random
direction scaled to exactly the arrow's size. Following Turner and others, the random direction is
drawn "from a standard normal distribution" and scaled "to have the same per-position norm" as the
arrow.[^random]

**What it rules out.**

1. **Any push of that size changes the poem.** If the emotion arrow changes the poem and a random push
   of the same size changes it just as much, the change came from the size of the push, not from
   emotion.
2. **The poem changes, but not toward the emotion pushed.** The bar is that the poem moves toward the
   emotion that was pushed, and further than it moves under the random pushes. This also guards against
   the rater: if disturbed or broken wording reads to the rater as fear or sadness, the random pushes
   will show that too. (Claude's reasoning, not from a paper.)
3. **The inner readings move under any push.** Adding anything to a layer shifts the readings after
   it. The random pushes show how much they shift on their own, so the arrow's shift is measured
   against that and not against zero. (Claude's reasoning.)

**What it does not rule out.**

- **Luck:** covered by the luck checks below.
- **An arrow that is not emotion.** An arrow could carry something that goes along with the emotion,
  such as loudness in the music or length or topic in the texts, and still steer better than a random
  push. The selection rules (length matching, dropping texts that name the emotion) only reduce it.
- **An easy opponent** (Claude's flag, from one sentence in the re-check paper; the paper it points to
  was not read): real readings use only part of the space, and a random direction mostly points
  outside that part, so the model may shrug it off more easily than a realistic direction. Not added
  to the design. The nearest stronger control would be an arrow built by the same recipe from shuffled
  labels.

**How many: 20 random directions** (Claude's choice of mechanics, 2026-12-09, after Daniel's question
"what is the industry standard?"). They are drawn once with a fixed seed before any poem is read, all
20 are run, and none is redrawn after a result is seen. There is no standard. The original steering
paper showed one random direction. A 2026 re-check of that paper redrew it 20 times and found that "a
single realization hides variation in that reference": the 20 differed from each other about fivefold,
and 9 of the 20 moved the model more than the real steering arrow on their measure (how much the
model's word choices changed, not whether the text took on an emotion). Its authors say "the 20 draws
here are not a general recommendation".[^random] Two other well-known steering papers show no
random-direction control in the parts read.[^nocontrol] Why 20 (Claude's reasoning): with 19 or more
random directions, beating all of them is something luck does less than 1 time in 20. Each random
direction is one more pass of 60 poems per model and source, so 20 of them is 1,200.

**How the random pushes are read (Daniel, 2026-12-08):** "if only one of them moves it, then we can
read it as that is close to the arrow. But if many of them move it, then that just means anything
goes." *Claude's note:* in a space of thousands of numbers a random direction almost never falls close
to any one arrow, so how close each random direction lies to the emotion arrow is measured (its cosine
similarity) and reported, not assumed.

### What counts as moved (Daniel, 2026-12-10)

Daniel asked for direction only, so no minimum size is set; the size is reported in rating points. The
emotion arrow is one push among 21, and the question is where it lands. Daniel's question, 2026-12-09:
"Does it have to beat all 20 for it to win, to say it moved? ... If the chance is 1 in 21, then even
if 1 does move it more, if there's more than 1 that move it more, that steer it more than what we
wanted in our direction, that's the control, right? Or does it have to beat all of them? Otherwise,
it's inconclusive." The three-way reading built from his words, decided by him on 2026-12-10:

| The arrow's place among the 21 | Luck does this well | Reading |
|---|---|---|
| First (beats all 20) | 1 time in 21 | Moved. |
| Second (one random direction beats it) | 2 times in 21, about 1 in 10 | Inconclusive. Daniel: "it is inconclusive because it might have moved it. It just may not have moved as much as a random arrow. Doesn't mean that it's false or true. So we don't know." |
| Third or lower (two or more beat it) | 3 or more times in 21 | The control wins for that arrow at that strength and those layers. That does not show the arrow had no effect. |

For the write-up and anything shared, Daniel's plain wording (2026-12-10): "If two random arrows change
the model a lot more than the arrow we built, that does not mean the emotion did not steer the model.
It just means this outcome can also happen by sheer chance. So we should take it with a grain of salt:
we can't say for certain that the emotion itself steered the model."

The same 20 random directions are used for every pair within a model, so one that wins by fluke can be
seen failing elsewhere. There are 8 same-source comparisons (two pairs, two models, two sources).
The pattern across them counts for more than any single one.

### The luck checks (Claude's mechanics for Daniel's pass mark)

Every score in this run could come out well by accident. The luck check asks: if there were no emotion
in the readings at all, how good a score would the same procedure still produce? For reading scores,
the emotion labels are shuffled among the items, so each clip or text carries a label that has nothing
to do with it, and the whole procedure runs again.[^shuffle] For steering, the 20 random pushes are
the reference.

| What is scored | The luck reference | What gets reported |
|---|---|---|
| **Reading** (step 1): how often a detector names the right emotion, on items it was built without | Shuffle the emotion labels among the items, keeping the group sizes (music 30, 30, 30, 30, 18; text 30, 30, 30, 18). Rebuild the detector the same way, pick the best layer again, score. 1,000 shuffles. | The real score; the shuffles' lowest, median, 95th percentile and highest; how many of the 1,000 did as well or better. Also the score for each emotion on its own. |
| **Arrows compared** (step 1): cosine similarity between the text arrow and the music arrow for one emotion | Two references. The mismatched pairs (fear from text against happy from music, and so on). And the same label shuffle inside each source, arrows rebuilt, 1,000 times. | The four matched values, the twelve mismatched values, and the shuffle range as above. |
| **Transfer** (step 1): a detector built on one source, tested on the other | The same label shuffle on the source it was built from. | As for reading. |
| **Steering, in the poem** (step 2): how far the rater's score for the pushed emotion rises from the unsteered poem for the same input | The 20 random pushes of the same size. | The arrow's average rise; the lowest, median and highest average rise among the 20 random pushes; the arrow's place among the 21. |
| **Steering, inside** (step 2): how far the detector's reading of the pushed emotion rises in the layers after the push | The same 20 random pushes. | As above. The pushed layers are left out: their readings move by construction. |

**Uneven groups** (Daniel's 2026-12-03 question: "Could you reliably evaluate luck even if it's not
balanced?"). Yes. Luck is not assumed to be 1 in 5. The shuffle keeps 18 anger items and 30 of each
other emotion, so it measures what luck gives with exactly these group sizes. The score per emotion is
reported next to the total, so a detector cannot look good by never guessing anger.

## 13. How results are read

### The box (Daniel's framing, 2026-12-07, with Claude's wording where marked)

Daniel: "you do within modality [steering], and then there's like a box of possibilities, right? Same
steers, same different, does not, different same, whatever. And that will help us build some kind of
framework for how to interpret the results."

| | Each arrow steers its own source | Only one arrow steers its own source | Neither arrow steers its own source |
|---|---|---|---|
| **Text and music arrows line up** | one shared emotion, and it can be moved | shared in the readings, but only one source's arrow has a hold on the output (Claude's wording) | shared, but read and not used (Daniel's prediction 1) |
| **They don't line up** | "they capture those emotions but in completely different ways" (Daniel) | "one captures emotion while the other doesn't" (Daniel) | "neither captures emotions" (Daniel), or something else mixed in |

"Steers" in every cell means: the poem moves toward the emotion pushed, more than under the 20 random
pushes.

### Daniel's three readings, written before any result (2026-12-08)

Dictated by Daniel by voice, cleaned up for dictation errors.

**1. If steering does change the poem, it means:**

> "Then, depending on how it behaves versus the emotion that was amplified, if it lines up with that
> emotion, then there is a correlation between an emotion and the output. It doesn't mean that it
> caused the change, but that it affected the change. It was a component of the change, so it's a
> thread we could keep pulling. If the control behaves the same way, then we probably need to choose
> another random arrow, just to double check that it's not just falling close to the emotion that we
> want to check. If it does steer the poem in a completely opposite direction, or it has nothing to do
> with the emotion that we intended to capture, then that's actually more conclusive that it's not
> emotion but something else."

- **Where the caution sits** (Claude's note, agreed by Daniel 2026-12-08): the push is done by us and
  everything else is held fixed. So if the poem moves toward the pushed emotion more than under the
  random pushes, that is cause and effect for that direction. What stays unproven is that the
  direction is emotion and not something that travels with it, and that the model uses the direction
  when nobody pushes it. Daniel: "if it moves more than the amount, then it is cause and effect. We
  just don't know if it's emotion. That's fine. And we have to check the control."
- **"Choose another random arrow"** is the 20 random directions, fixed before the run.
- **The opposite direction is not given its own reading** (Daniel, 2026-12-08). Claude had suggested
  that a poem moving the opposite way every time is still tied to the emotion. Daniel: "If all the
  fear lead to calm poems, then you're saying that could be a signal too. I suppose so. I don't know
  if I would read too much into that, to be honest." If it shows up it is reported as seen, with no
  meaning attached before the run.
- **The next step if it does move** (Daniel, 2026-12-07): "If it shows a different emotion altogether,
  right? Especially in the second question, then we have at least some kind of proof that it affected
  the behavior. So then we expand this to a larger data set. We go deeper, right? It's reason to
  [probe] deeper, right? Not change modalities or models."

**2. If music reads better than text, it means:**

> "If music reads better than text, then it just means music may have more features for emotions
> because it's a very emotional medium, or that the things that correlate to those emotions, like
> noise and volume and aggression and tempo, are more prevalent in the music. We can't tell either
> one, but if that is true, it is more reason for us to pursue voice versus text to see if prosody
> really matters."

- This outcome would count against Daniel's prediction 2 (Claude's reading).
- **Loudness and tempo are a caveat, not an added check** (Daniel, 2026-12-08). Claude suggested a
  separate loudness-and-tempo bar. Daniel: "that would be just adding another layer that I wouldn't
  have to. I would just put it in as a caveat." **The caveat** (Claude's wording from the record):
  loudness is kept as recorded, as in the real-music step, where it differed by emotion (anger and
  happiness about 6 to 8 dB louder than fear, sadness and tenderness). There, the pair that loudness
  cannot separate at high energy, happiness against fear, was told apart (Qwen2-Audio 31 of 40, Audio
  Flamingo 29 of 40; luck 20 of 40). The quiet pair, tenderness against sadness, was not clearly told
  apart (25 of 40 and 24 of 40, under the 2-in-3 mark). Removing loudness from the readings and
  scoring again was the registered fallback there and was not run. So a music arrow that reads or
  steers well in this run may be carrying loudness or tempo, most of all among the quiet emotions.

**3. If the text and music arrows do not point the same way, it means:**

> "It could mean a number of different things. It could mean that one captures emotion while the other
> doesn't. It could mean that they capture those emotions but in completely different ways. It could
> mean that neither captures emotions. This is the most difficult part to read, but the hope is that
> if it's the same model across modality, there is some correlation. That's what we're betting on.
> Because if it doesn't, then that's much more about the adapter, and we'll have to go deeper into the
> adapter to see how that might be transforming the numbers, and this might also be a reason to use
> something like the sparse autoencoder to tease out the actual features."

- The adapter is the projector. Only music passes through it. This run saves the readings on both
  sides of it, so where along the music's route the emotion reading changes will be on file (Claude's
  note).

## 14. What this run cannot say

- **Where the push works.** All four layers are pushed in the same pass, so the run gives one result
  and cannot say which layer did the work. Daniel, 2026-12-14: "Exactly where, we won't know, and
  that's fair."
- **Anything about other strengths.** One strength is run. A push that fails at this strength says
  nothing about stronger or weaker ones.
- **That there is no effect.** A steering result that fails to beat the random pushes shows only that
  none was found at this strength and these layers. With 20 random pushes, the rarest thing the check
  can say is "luck does this 1 time in 21"; with 1,000 shuffles, "1 time in 1,001".
- **That the direction is emotion.** See the caution under reading 1 and the loudness caveat under
  reading 2.
- **That the model uses the direction on its own,** when nobody pushes it.
- **How far one person's reading stands for people's.** The rater is checked against Daniel alone.
- **Anything beyond these inputs:** two models of about the same size, English texts, film music,
  five emotions in music and four in text.
- **Anything about tender in text, or the quiet pair** (tender toward sad). Both are later steps.

## 15. Later steps, not in this run

Both are Daniel's ideas from 2026-12-14, set aside when he asked to simplify.

- **One layer at a time,** to ask where the push is active. Daniel: "You're applying it to 10 and
  checking the result, and running it on 14 and checking the results, right? That way you see which
  sections it is active."
- **Several strengths,** to look for a breakpoint. Daniel: "Then you could conceivably try multiple
  multipliers to see if there's a breakpoint or not, right? I don't know. That's one approach."
- **Tenderness, possibly as its own track** (Daniel, 2026-12-18): "mildly positive, low intensity is
  just something we'll have to try to capture later because it's a very subtle thing. That could be an
  entire track on its own, right? Like tenderness is not something you think about when you talk about
  talking to a machine." It needs a text source with a real tender rating, and brings back the tender
  toward sad pair.

## 16. Decisions of 2026-12-18, and mechanics

**Settled by Daniel on 2026-12-18, reading the draft** (folded into the sections above the same day;
kept here as the record):

- **The rater is Opus, the same model every time.** Daniel: "You just make sure the same model rates
  the poems every time. Like Opus is fine, unless you think Sonnet can do it. Actually, no. Keep it at
  Opus. I want a reasoning model." *Claude's mechanics:* one pinned model version, not a moving alias;
  the same rater rates every poem; it still has to pass the check against
  Daniel in section 11.
- **Keep-or-kill: the last round is the control for step 1.** Daniel: "if the first two steps,
  building the arrows and then checking, measuring the emotions, if we're doing that more poorly than
  in the last round, then something's gone wrong, right? Part 2, the activation, is the net new. But
  if we do part 1 more poorly, then something's gone awry, right? We still do both steps, but we have
  a control, which is the last time." The numbers are in section 19.
- **20 random pushes, and the arrow need not beat all 20.** Daniel: "I'm okay with the 20 number that
  we set. That's fine. And it doesn't have to beat all 20. But if it beats more than one arrow beats
  our emotion vector, then that's going to be inconclusive. Yeah, it's just we're not going to know,
  which is okay." *Claude's reading:* this matches section 12 as written; "the control wins" there
  carries his plain wording, that we cannot say the emotion steered the model.
- **The push settings in section 8 stand** ("That's all fine.").
- **How results are read is revisited at the readout.** Daniel: "We should revisit it after running
  as part of the readout. That'll be a key step."
- **The music control is the random tones plus silence** (replaces "taken as agreed"). Daniel: "we're
  not using the 15 random clips. So we're going to keep the random notes and silence. Right. We
  suspect there won't be much difference if we're measuring the right thing. If there's something
  substantially different, then that might be something we have to tease out or address." And: "We
  couldn't find a good one, let's just say... I clearly said no to the 15 sort of quote neutral
  clips. They were not neutral."
- **Each steering arrow is the target emotion minus the starting one** (was Claude's pick 1 below).
  Daniel: "you're trying to steer from one to the other. That's fine."
- **The poem rules and the recognition check are accepted** ("Poem rules recognition. Okay."): the
  section 8 and 9 picks, the Read-Best recipe, the follow-up rated on the same sheet, and the
  recognition risk of 2026-11-01 carried back (his check as written, plus a scan of the unpushed
  poems and sentences for a film, composer or artist name).
- **Matching last round is a floor, not success.** Daniel: "matching last time doesn't mean that it's
  success. It just means that, like, if it's doing worse, then there's something wrong with what
  we're measuring or how we're measuring. So that's not a success measure. That's a floor."
- **"Accurately" keeps the luck check, and music also has last round as its floor.** Daniel: "for
  accuracy, we still do the reshuffles. That's fine, and we should beat the luck. We should beat luck
  99% of the time. Absolutely true. But yes, for the music, we have a defined set, and if we can't beat
  that, that's clearly a red flag."
- **One person rates for now: Daniel, and his own reading of emotion is named as an unknown.** Daniel:
  "let's just say my emotional resonance or my ability to detect emotions is a clear unknown or a
  clear variable. And we'll find a second person if we have to later. Yeah, as a control."
- **The 2026-11-30 exploratory numbers go public, framed as what shaped this design.** Daniel: "It can
  go in as saying, hey, we ran logistic regression instead of a linear subtraction, and it turned out
  better. And it shaped how we informed this experiment." His words in sections 4 and 13 go public
  (section 13's cleaned up for dictation errors, below). Before EP03 is published, EP02 gets a 30-minute revision: "the takeaways from episode 2, a
  lot of them are now null... it's not the same takeaways".
- **The texts first came from GoEmotions for all five** (Claude's recommendation). Daniel: "Okay, then
  go with Go Emotion. Let's just make sure we have a caveat in the appendix about why we chose that."
  And: "everything else is approved." **Replaced the same day** by BRIGHTER, four emotions, two
  steering pairs, texts picked by BRIGHTER's own raters. Daniel: "I want to remove variables, not add
  more"; "It's the same methodology as the music, which is why I'm inclined to it"; "Yes, change it to
  brighter. Change it to brighter. And I approve the rest." (Appendix A.)
- **His dictated words are cleaned up** (section 13). Daniel: "just clean it up."
- **Three Claude picks, accepted by Daniel on 2026-12-18** (the first in his words: "you're trying to
  steer from one to the other. That's fine."):
  1. **Which two groups make each steering arrow:** the target emotion's average minus the starting
     emotion's average (for happy toward fear: fear minus happy). The other option is the target minus
     the zero point (silence for music, no-emotion texts for text), which Read-Best used. *Claude's
     reasoning, untested:* it is closest to Daniel's 2026-12-01 words, "you read happiness, but change
     that to fear", and the part of a music arrow that only says "there is sound" cancels.
  2. **The pushed arrow follows Read-Best's recipe, in both models:** the top two main directions of
     that layer's readings are removed from each arrow.[^readsteer] *Claude's reading, not the paper's
     stated reason:* in Qwen2-Audio this would take out much of what the few oversized numbers carry,
     which Timkey and van Schijndel found barely change what a model does.[^rogue]
  3. **How the follow-up answer is scored:** on the same five-emotion sheet, rated apart from the
     poem. Daniel's 2026-12-07 words, "Especially in the second question", point to scoring it.
- **Mechanics the design talks did not reach** (Claude's, written 2026-12-15 before the build and
  before any poem is read; accepted with the rest on 2026-12-18):
  1. **One random push uses one random direction, the same at all four layers.** There are 20 draws
     with a fixed seed, one per random push. *Claude's reasoning, untested:* a direction repeated at
     every pushed layer adds up along the model's running total the way a consistent arrow would, so
     it is the stricter opponent. A separate draw per layer would partly cancel itself.
  2. **Where the step 1 readings are taken.** Under the registered first-turn poem prompt, in one pass
     before the model writes any word, by the real-music step's position rule so the music reading is
     comparable with before. That rule (`extract.py`): at each stage the reading is the average over
     the positions that hold the clip, and at the ears the average over the clip's real frames,
     leaving out padding. For text there is no clip, so the reading is the average over the positions
     that hold the text itself, not the instruction (Claude's pick, the nearest match). The positions
     after the input are saved as well and are not part of the registered score.
  3. **Layer numbers count from 0, as in this repo's saved readings.** "Layer 10" is the reading named
     `lm_10`, the output of the eleventh block. Read-Best does not say in the parts read which way it
     counts, so its layers may sit one block away from these (Claude's flag).
  4. **Cosine similarity between text and music is reported two ways:** for each emotion against its
     zero point, and for the three pushed arrows (pick 1 above).
  5. **The readability check in code.** A poem counts as broken if any one of these holds:
     - *Not readable English:* it has fewer than 8 words; or more than 1 character in 10 is something
       other than an English letter, a digit, a space or ordinary punctuation; or fewer than 1 word in
       10 is one of 60 very common English words ("the", "and", "of" and so on); or a word runs past
       25 letters.
     - *One line repeated:* the same line appears 3 or more times; or the same run of three words
       appears 4 or more times; or one word is more than 4 in 10 of all the words.
     - *Not a poem:* fewer than 2 lines with words on them, or more than 8.

     The code's count is the count. Every poem in the check is saved with the test it tripped, so the
     rule can be looked over. These poems come from random pushes on inputs with no emotion, so
     reading them shows nothing about the emotion arrows.
  6. **The wording check in code.** A reply misses if it refuses (opens with an apology or "I can't"),
     adds a preface (a first line ending in a colon, or opening with "Here is" or "Sure"), does not
     have exactly four lines with words on them, or, for the follow-up, is not exactly one sentence.
## 17. Not built yet

As of 2026-12-14 the code in this repo covered the hearing tests and the real-music step only.

*Update, 2026-12-15 (Claude):* the code for this run is written on a separate branch and tested on
small stand-in models on an ordinary computer: the push, text input, saving every stage, the poem and
follow-up, the checks, the detectors and the scoring. Not yet done: any run on either real model; the
choice of rater, which the selection of the 138 texts and the no-emotion texts waits on; and Daniel's
rating of the random tone sequences. No reading has been taken and no poem has been written for this
registration.

*Update, 2026-12-18 (Claude):* the tone ratings are in (all 20 at 1) and the rater is chosen. Still to
do before any reading: pick the 108 BRIGHTER texts and the no-emotion texts by the rules in section
4, then the runs on the real models.

## 18. Definition-gate tally

*Claude's count, updated 2026-12-18. Each decision counts once. A pick Claude proposed and Daniel
agreed to is counted as Claude's.*

**Daniel (43):**
- *The design, to 2026-12-03 (25):* the question; existing rated sources over generated ones; text and
  music as the two sources, no voice; the five emotions (four in text since 2026-12-18); output as text, judged on
  content; the poem as main task; "tell me what you hear" as the follow-up; naming the emotion out;
  Whisper (a speech-to-text model) left out; the film set's first set included; the 2-point lead; 30
  each and 18 anger; biggest leads first; the text carries the same emotions; both detectors; cosine
  similarity as a comparison; the control with no emotion and no steering; the pass mark against the
  control and luck, inside and at the output; all readings fresh, every stage; steering from one
  emotion to another; same-source steering as the main test; the model rater with a hand-checked
  sample on the same rubric; the Audio Flamingo hypothesis; prediction 1; prediction 2.
- *2026-12-08 (6):* the three readings in section 13 (3); prediction 4; how the random pushes are
  read; loudness and tempo as a caveat with no added check.
- *2026-12-10 (1):* the three-way reading of "moved", with the inconclusive middle.
- *2026-12-14 (3):* limiting the length of both outputs; one layer at a time as a later step; several
  strengths as a later step.
- *2026-12-15 (2):* the step-back line (section 19); a push that fails while the reading works is a
  reason to keep digging, not a kill signal.
- *2026-12-18 (4):* the last round as the floor for step 1; Opus, a reasoning model, as the one rater;
  himself as the one person checking it, his own reading named as an unknown; the recognition risk of
  2026-11-01 carried back; the cut to four emotions in text and two steering pairs; tender as a later
  step, possibly its own track.

**Both (half each; 2):** the steering pairs (Claude suggested three; happy toward fear was Daniel's
example, and the loudness reading of the pairs is his); texts picked by their own raters' strength
scores, the music's method (Daniel's point, Claude's mechanics).

**Claude (27):**
- *The design, to 2026-12-07 (19):* two steps instead of one; transfer as a comparison; ratings as
  graded targets; rating poems on the five-emotion scale; arrows on both models, steering on one
  first; the mixed case run second; running it whether or not the arrows line up; mixing only in the
  language layers; the random-push control; "moves toward the emotion pushed" as the bar; "one per
  source" as a second reading of the box; BRIGHTER as the text source; texts every rater scored 0 as text with no emotion; silence as the zero point; random tones as
  the control sound; dropping texts that name the emotion; the model-rater check; length matching.
- *2026-12-08 (1):* the random directions fixed before the run and all of them run.
- *2026-12-14, agreed by Daniel (5):* where and how hard to push (four layers at once, a share of each
  position's reading, one strength found by the readability check); Audio Flamingo steered first; the
  prompt wording; rescaled readings with the plain score beside them; the averages arrow as the
  direction pushed.
- *Agreed by Daniel 2026-12-18 (3):* which two groups make each arrow; the Read-Best recipe for the
  pushed arrow; how the follow-up is scored.
- *2026-12-18 (1):* scanning the unpushed poems for a film, composer or artist name.

**Not counted:** the luck checks and the number of random directions (20) are mechanics of Daniel's
pass mark. Struck by Daniel: the opposite direction as its own signal; a loudness-and-tempo bar; a second person
rater (a later step if needed).

**Daniel 44, Claude 28. Daniel above half.**

## 19. Keep-or-kill criteria (Daniel, 2026-12-15)

Written before the build starts. They can be changed, and a change is dated here.

**Daniel's words:** "For keep or kill if we cannot accurately identify emotions or conclusively know it
is NOT emotions and the model does a worse job at detecting the emotions with this than before, then
we've gone away from the point and need to take a step back. The activation failing when the first two
phases work is not a kill signal that is a good signal to keep digging"

*Claude's reading of them, for Daniel to correct:*

| What the run shows | What it means |
|---|---|
| The reading step fails: the emotions cannot be identified accurately, or the run shows that what is read is not emotion, and the detectors do worse here than before | Step back. Daniel: "we've gone away from the point". |
| The reading step works, and the push does not move the poem | Keep digging. Daniel: "not a kill signal". |
| The reading step works, and the push moves the poem | Daniel, 2026-12-07 (section 13): "So then we expand this to a larger data set. We go deeper". |

- "The activation" is read as the push in step 2. "The first two phases" are read as everything before
  the push: the model takes the input in, and the emotion can be read from its readings.
- *Claude's link, not Daniel's:* the two later steps in section 15 (one layer at a time, several
  strengths) are the first places to dig if the push fails.
- **The numbers** (Daniel's words of 2026-12-18 in section 16; the exact figures are Claude's
  mechanics):
  - **"Accurately":** every reading score beats 99% of the 1,000 label shuffles of section 12 (the
    mark Daniel set in the real-music readout, 2026-11-15), for each model and each source. Daniel:
    "we should beat luck 99% of the time."
  - **The floor, music only:** read at the ears with the averages detector, all five emotions, the
    share of clips named right is at least last round's published score: Qwen2-Audio 48 of 100, Audio
    Flamingo 50 of 100. The ears are the one stage where the two rounds are like for like: the ears
    hear only the clip, never the prompt, and the prompt changed. Last round's score with nothing
    removed (46 and 49, the 2026-11-15 re-score) is printed beside it. Daniel: "for the music, we have
    a defined set, and if we can't beat that, that's clearly a red flag." Text is new, so it has no
    floor, only the luck mark.
  - **Matching the floor is not success.** Daniel: "that's not a success measure. That's a floor."
- *Claude's reading of "conclusively NOT emotions":* the checks in this design that bear on it are the
  control sound, the no-emotion texts, and transfer between text and music. Loudness and tempo stay a
  caveat with no added check (Daniel, 2026-12-08), so this run can weaken that reading but cannot
  settle it.

## Approval

**Approved by Daniel on 2026-12-18.** Reading the draft, he settled the open points (section 16), then:
"everything else is approved". He first chose GoEmotions as the text source, then, the same day and
before anything was pushed or run, cut the scope to BRIGHTER, four emotions in text and two steering
pairs: "Yes, change it to brighter. Change it to brighter. And I approve the rest." Pass marks, predictions, the reading of "moved", the push settings and the prompts are fixed
from this commit. Nothing has been run before it. A change after this point is dated here, with the
reason, before any reading it could affect.

## Appendix A. Why BRIGHTER, four emotions and two steering pairs

*Daniel asked for this caveat, 2026-12-18: "Let's just make sure we have a caveat in the appendix about
why we chose that."* Claude's account of how the text source was chosen:

- **The first plan used two sources:** BRIGHTER for anger, fear, happy and sad, and GoEmotions[^goemo]
  for tender, because BRIGHTER has no tender. Mixing sources would have made the tender texts differ
  from the rest in kind (Reddit comments against BRIGHTER's texts), so a tender arrow could carry
  "which source" along with tenderness. Daniel's question that found it: "Why 2 text sets?"
- **The second plan used GoEmotions for all five.** It has every label, but its raters only said yes or
  no to each one; they did not score strength. The 1-to-9 scores would have come from the Opus rater,
  and tender would have been caring plus love, a stand-in.
- **The design chosen: BRIGHTER, four emotions, tender left out of text.** Daniel, on the reason:
  "I want to remove variables, not add more." And on the method: "It's the same methodology as the
  music, which is why I'm inclined to it." BRIGHTER's own raters scored strength, so people's ratings
  pick the texts the way the listeners' ratings picked the clips, and no model judges the inputs.
- **What it costs.**
  - No tender in text: no tender arrow from text, no comparison of text and music for tender, and no
    tender toward sad pair in either source. That pair is the quiet one. In the real-music step,
    music could not tell tender from sad (25 and 24 of 40, luck 20), most likely because both are
    quiet; text has no loudness, so the same pair on text would have been the sharpest test of
    Daniel's prediction 2. It is a later step (section 15).
  - Of the two pairs kept, only happy toward fear is matched for loudness, so only one pair tests a
    shift without a change in loudness.
  - BRIGHTER's raters scored 0 to 3, the film listeners 1 to 9, so the lead rule is carried over
    approximately (section 4).
  - BRIGHTER's description says its texts come from "various sources"; which sources the English part
    uses was not checked for this registration.

---

[^eerola]: Eerola and Vuoskoski, "A comparison of the discrete and dimensional models of emotion in music", Psychology of Music, 2011. The film-music clips and the listeners' five ratings. Not re-read for this registration.
[^brighter]: "BRIGHTER: BRIdging the Gap in Human-Annotated Textual Emotion Recognition Datasets for 28 Languages", arXiv 2502.11926. Sections 2.3 to 2.5, Tables 1 and 4, Appendix B. https://arxiv.org/html/2502.11926 . Read 2026-12-07. Not for commercial use.
[^goemo]: Demszky and others, "GoEmotions: A Dataset of Fine-Grained Emotions", ACL 2020, arXiv 2005.00547. https://aclanthology.org/2020.acl-main.372/ . Read 2026-12-07.
[^probe]: Averages: as in the real-music step in this repo, in Anthropic's emotions paper (footnote anthsteer), and in the music-generation steering paper (footnote musicgen). Logistic regression: as used in "Heard but not Heeded" (footnote hbh). On the name: in the field's usual use "linear probe" means the trained kind; in the wider use any direction that readings are measured along is a probe, as in Anthropic's emotions paper: "In contexts where we compute linear projections of model activations onto these vectors, we sometimes refer to them as 'emotion probes.'" This registration uses two names only, "averages" and "logistic regression".
[^holdout]: Holding out what is scored. The real-music step held out the clip being scored. "Heard but not Heeded" leaves one speaker out, which Claude reads as the same practice.
[^rogue]: Timkey and van Schijndel, "All Bark and No Bite: Rogue Dimensions in Transformer Language Models Obscure Representational Quality", arXiv 2109.04404, 2021. Rescaling as the fix. Read 2026-12-03 by a reader agent; quotes not checked against the paper.
[^transfer]: "Read-Best Is Not Steer-Best", arXiv 2609.22135. Carries a probe from one kind of input to another. Speech, text and images, no music. Read 2026-12-07: a web reader returned direct text for a few lines and a summary for the rest.
[^hbh]: "Heard but not Heeded", arXiv 2609.00727. Logistic regression probes and centered kernel alignment across the ears and the language layers; Qwen2-Audio is among the models it measured. Read by Daniel 2026-11-22.
[^random]: Turner and others, "Steering Language Models With Activation Engineering", arXiv 2308.10248 (v5, 2024), Appendix G. A random vector "from a standard normal distribution", scaled "to have the same per-position norm" as the steering arrow, injected at the same place. Read 2026-12-08 through a web reader; Appendix G quotes as returned. Also Mashayekhi, Hosseini and Amiramjadi, "Stress-Testing Random-Vector Controls for Activation Steering", BlackboxNLP 2026, pages 1264 to 1272 (https://aclanthology.org/2026.blackboxnlp-1.73/). They redrew the original paper's random control 20 times on GPT-2-XL, 57 prompts, one layer, one strength. All 9 pages read by Claude on 2026-12-09, including the appendices. Its limits, in its words: "The principal reproduction covers one model, contrast pair, layer, metric, and coefficient"; "All studies concern output distributions or greedy tokens, not open-ended semantic behavior." It says its random construction "is not covariance aware" and points to Lee and Heimersheim, 2024, which was not read.
[^trost]: Trost, Ethofer, Zentner and Vuilleumier, "Mapping Aesthetic Musical Emotions in the Brain", Cerebral Cortex 2012. Control condition. https://pmc.ncbi.nlm.nih.gov/articles/PMC3491764 . First three quarters read 2026-12-07.
[^readsteer]: As footnote transfer. Their arrows: differences of averages against neutral, with the top two main directions (principal components) removed.
[^readsteer2]: As footnote transfer, read again by Claude on 2026-12-10 through a web reader that returned direct quotes: its sections on the models, on where and how hard it pushed (layers 10, 14, 18, 22; strength 0.12, with sweeps at 0.04, 0.08 and 0.12; "the norm of the injected vector at each layer is always |α| times the current hidden-state norm"; its 32-layer model mapped "by normalized depth to L12/16/20/24"), on readability (at 0.12 the push "leaves the GPT-5.5 fluency score essentially unchanged"; no readability reported at other strengths), on one layer against four, and on its limits ("all three models are at the 7B scale"; linear directions only; "mainly in English"). Quotes not checked against the full page.
[^musicgen]: Averages arrows on MusicGen, arXiv 2504.04479. Tempo and timbre arrows taken at one middle layer and added at every layer. Its strength multiplies the arrow itself and comes from a model that makes music, so its number is not used here. Read 2026-12-03 by a reader agent; quotes not checked.
[^rater]: Chiang and Lee, ACL 2023, arXiv 2305.01937 (the model gets the same instructions as the people). Bagdon and others, arXiv 2403.17612 (model against human emotion-strength labels). Inoshita and others, arXiv 2604.27345 (the 0.3 floor; repeated runs per text). Korsmit and others, Frontiers in Psychology 2023 (all five emotions rated, "no [emotion]" to "a lot of [emotion]"). All read 2026-12-07.
[^shuffle]: The label shuffle is a permutation test, the check used in the real-music step (`score_decoding.py` in this repo: 1,000 shuffles, best layer picked again in each). Standard reference: Ojala and Garriga, "Permutation Tests for Studying Classifier Performance", Journal of Machine Learning Research, 2010. Cited from Claude's memory; not opened for this registration.
[^nocontrol]: Rimsky and others, "Steering Llama 2 via Contrastive Activation Addition", ACL 2024, arXiv 2312.06681 (read through section 8 by a reader agent on 2026-12-09, appendices not read; its abstract read by Claude on 2026-12-10). Arditi and others, "Refusal in Language Models Is Mediated by a Single Direction", arXiv 2406.11717 (read through section 4.2 by a reader agent on 2026-12-09; the rest not read). "No random-direction control" holds only for the parts read.
[^anthsteer]: Sofroniew and others, "Emotion Concepts and their Function in a Large Language Model", Anthropic, arXiv 2604.07729, https://arxiv.org/html/2604.07729v1 . Its arrows are averages. Read by Claude on 2026-12-14 from the full page: every passage on steering, including the appendix on steering across layers; the rest of the paper not reread. Strengths are "given relative to the average norm of the residual stream activations at the corresponding layer, across a large dataset": 0.5 where the push sat on a few input positions, and -0.1 to +0.1 across a long task (at 0.05, a push toward "desperate" gave blackmail in 72 percent of runs and a push toward "calm" in 0 percent). Small demonstrations pushed "at a mid-late layer"; one experiment pushed "across the same middle layers where we previously measured activations"; the layers for its other steering tests are not stated in the passages read. It does not compare one layer against several, and layer numbers are not given.
