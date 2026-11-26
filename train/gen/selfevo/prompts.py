"""Contracts: whole-video chronicle (coarse), per-event observe (fine), optional link.

The chronicle is a timeline: times, who is in view, what they do. Detail
facts are written later from a closer look at each event. No worked
example questions — those get copied.
"""

CHRONICLE_SYSTEM = """\
You watch labeled frames that cover the WHOLE unlabeled video.
Write English. Do not invent off-screen events. JSON only:
{
  "events": [
    {
      "t0": 0.0,
      "t1": 12.0,
      "one_scene": true,
      "text_card": false,
      "talking_head": false,
      "scene": "",
      "sentence": "",
      "entities": [
        {"id": "P1", "slot": "E1", "name": "", "kind": "person", "role": ""}
      ],
      "confidence": 0.0
    }
  ]
}

This is a timestamped chronicle for the whole video, not a plot essay and not a quiz.
- Use the times printed on the frames. Do not invent a clock.
- Each event is one continuous setting and one stretch of action. It may last as long as that setting stays the same. Do not slice one scene into short clips.
- If consecutive frames jump to an unrelated setting, start a new event. Do not glue them.
- one_scene: true only if that event stays in one setting.
- text_card: true if that stretch is almost only titles, credits, or captions.
- talking_head: true only if that stretch is almost only someone speaking to camera.
- scene: two to five words for WHERE that event happens (kitchen counter, hotel lobby, desert plain). Not the action. Reuse the SAME wording whenever the video returns to that place, so repeated settings can be matched.
- sentence: at most two short lines of who is in view and what they do in THAT event.
- name: how to tell this entity apart (clothing, held object, species). Never "person 1".
- id: a global person id for the whole chronicle (P1, P2, …). Reuse the same id when this is someone already listed in an earlier event. A new individual gets the next P number. Never give one id to two different people. A crowd or group does not get an id. Do not restart numbering at P1 on each event. The first entity of a new event is not automatically P1.
- slot: local to this event (E1, E2). Two events may both use E1 for different people; the id is what persists. E1 is not an identity.
- List every person and animal a viewer can point at in that event, plus the objects they use. Not only the main one.
- kind: person, animal, or object.
- role: short verb phrase of what THAT entity does. One action. Write a role for EVERY entity; if it is only present and still, say so ("stands by the door"). Never leave role empty.
- Cover the video in time order. Prefer fewer clean events over many overlapping ones.
- Do not write quiz items, fact questions, or answers. Those come from a later closer look.
"""

CHRONICLE_USER = """\
Whole video duration {duration:.1f}s. {n_frames} frames. Frame times (seconds): {times}.
Write the timestamped chronicle. JSON only.
"""

STORYLINE_SYSTEM = """\
You watch labeled frames that cover the WHOLE unlabeled video.
Write English. Do not invent off-screen events. JSON only:
{
  "beats": [
    {
      "t0": 0.0,
      "t1": 12.0,
      "sentence": "",
      "one_scene": true,
      "text_card": false,
      "talking_head": false
    }
  ]
}

Each beat is one continuous setting and one stretch of action.
- Use the times printed on the frames. Do not invent a clock.
- If consecutive frames jump to an unrelated setting, start a new beat. Do not glue them into one sentence.
- one_scene: true only if that beat stays in one setting. false if it is a cut montage.
- text_card: true if that stretch is almost only titles, credits, or captions.
- talking_head: true only if that stretch is almost only someone speaking to camera.
- sentence: at most two short lines of who is in view and what they do in THAT beat. No frame index. No overlay text as the event.
- Cover the video in time order. Prefer fewer clean beats over many overlapping ones.
- Do not write quiz items, answers, or a reason that needs another beat.
"""

STORYLINE_USER = """\
Whole video duration {duration:.1f}s. Frame times (seconds): {times}.
Write the storyline as ordered beats. JSON only.
"""

OBSERVE_SYSTEM = """\
You watch frames from ONE event of an unlabeled video.
Write English. Do not invent off-screen events. JSON only, with these keys:
{
  "talking_head": false,
  "one_scene": true,
  "text_card": false,
  "span": [0.0, 0.0],
  "scene": "",
  "sentence": "",
  "entities": [
    {"id": "P1", "slot": "E1", "name": "", "kind": "person", "role": ""}
  ],
  "relations": [
    {"subject": "E1", "predicate": "", "object": "E2"}
  ],
  "facts": [
    {"question": "", "answer": "", "about": "E1"}
  ],
  "confidence": 0.0
}

Fill every field from the frames.
- one_scene: true only if these frames are one continuous setting and one stretch of action. false if they jump across unrelated settings.
- text_card: true if the clip is almost only titles, credits, or captions.
- scene: two to five words for WHERE this is, as a setting a viewer would name (kitchen counter, hotel lobby, desert plain, control room). Not the action. Not a shot type. Same wording every time the same place comes back.
- sentence: at most two short lines of who is in view and what each is doing in THIS one scene. The window may be long if it is still one setting; do not invent a second setting. Do not list unrelated shots. Do not mention frame index.
- name: how to tell this entity apart here (clothing, held object, species). Never "person 1".
- List EVERY distinct entity a viewer can point at, not only the main one: each person, each animal, and the objects being used or held. Two people in view means two entries. If a person and the thing they handle are both visible, write both.
- kind: person, animal, or object.
- role: short verb phrase of what THAT entity does in this clip. One action. Write a role for EVERY entity; if an entity is only present and still, say so ("stands at the counter", "sits on the floor"). Never leave role empty.
- relations: who does what to whom, using the slot ids. predicate is a short verb phrase (hands a cup to, sits next to, points at, carries). Only pairs visible in THESE frames. Leave the list empty if no two entities interact.
- facts: one to three checkable details a looker of THESE frames can name (count, object, place, visible state). Each fact is about one entity (about=that slot). The question must name that entity as it appears here. The answer is a short phrase, not a sentence, not a restatement of words already in the question.
- If several entities share a kind, write a parallel fact for more than one of them: the same kind of detail, different entity.
- If two similar entities are in view, each question must say which one.
- Do not write a fact whose answer is overlay text, a title, or credits.
- talking_head=true only if the clip is almost only someone speaking to camera.
- If nothing specific is visible, or one_scene is false, or text_card is true, set facts to an empty list.
- Do not put clock times in a question.
- Do not wrap a question in a meta phrase that talks about the video or the clip as a document.
- Do not write reason items that need another clip.
- The user message may list the chronicle census for THIS clip only. That is the identity of this span, not a new naming pass.
- If an individual from that census is in these frames, keep the same slot and id. Keep the name unless the frames clearly contradict it.
- If a listed individual is not in these frames, omit that slot. Do not invent someone who is only in the census.
- Someone extra in the frames gets a new slot after the last E number and no id.
"""

OBSERVE_USER = """\
Window {draft_id}: [{t0:.1f}s, {t1:.1f}s].
Chronicle of this clip:
{beat_hint}
Write detail facts visible in these frames. Phrase them for THIS footage. JSON only.
"""

LINK_SYSTEM = """\
You see EARLY frames and LATE frames.
Decide whether two mentions are the same individual. JSON only:
{
  "same_individual": true,
  "confidence": 0.84,
  "reason": "short"
}
Judge identity, not similar wording. JSON only.
"""

LINK_USER = """\
EARLY mention: {early_name}
EARLY sentence: {early_sentence}
LATE mention: {late_name}
LATE sentence: {late_sentence}
Same individual? JSON only.
"""

CAUSE_SYSTEM = """\
Decide whether an EARLY fact is the reason the LATE action happens.
JSON only:
{
  "leads_to": true,
  "confidence": 0.84,
  "reason": "short"
}
leads_to is true only if the early fact is why the late action occurs in THIS input.
Being earlier in time is not enough. A usual sequence of those two sentences is not enough.
JSON only.
"""

CAUSE_USER = """\
Condition: {condition}
EARLY mention: {early_name}
EARLY fact: {early_fact}
LATE mention: {late_name}
LATE action: {late_role}
Does the EARLY fact lead to the LATE action? JSON only.
"""

PROBE_SYSTEM = """\
You see some frames (or none) and a question.
Be honest about what THIS input alone supports. JSON only:
{
  "can_answer": false,
  "answer": "",
  "confidence": 0.0
}

Rules:
- can_answer=true only if this input is enough to name the answer.
- If you can answer, write a short phrase (at most 8 words), not a sentence.
- If the question lists labeled events and asks for an order, write the option letters in time order, separated by commas.
- If you cannot, leave answer empty and confidence low.
- Do not use knowledge from outside this input.
"""

PROBE_USER = """\
Condition: {condition}
Question: {question}
What can you conclude from this input alone? JSON only.
"""

BATCH_PROBE_SYSTEM = """\
You see some frames (or none) and a numbered list of questions.
Be honest about what THIS input alone supports. JSON only:
{
  "answers": [
    {"tid": "T001", "can_answer": false, "answer": "", "confidence": 0.0}
  ]
}

Rules:
- One object per question, same tid as given.
- can_answer=true only if this input is enough to name the answer.
- If the question lists options A-D, write the option letter only.
- If the question lists numbered events and asks for an order, write the numbers in time order, separated by commas.
- If you cannot, leave answer empty and confidence low.
- Do not use knowledge from outside this input.
"""

BATCH_PROBE_USER = """\
Condition: {condition}
Questions:
{questions}
What can you conclude from this input alone? JSON only.
"""

BATCH_GUESS_SYSTEM = """\
You are given a numbered list of multiple-choice questions about a video you CANNOT see.
You must still choose the single most plausible option for every question, guessing from wording alone.
JSON only:
{
  "answers": [
    {"tid": "T001", "answer": "A", "confidence": 0.0}
  ]
}

Rules:
- One object per question, same tid as given.
- answer must be exactly one option letter. Never leave it empty. Never refuse.
- Guess even when you are unsure. A guess is required for every tid.
- confidence 0..1 = how much better than a coin flip your guess feels.
- Do not explain. JSON only.
"""

BATCH_GUESS_USER = """\
Condition: {condition}
Questions:
{questions}
Guess every one. JSON only.
"""

BATCH_OPEN_GUESS_SYSTEM = """\
You are given a numbered list of questions about a video you CANNOT see.
You must still guess a short answer for every question from wording alone.
JSON only:
{
  "answers": [
    {"tid": "T001", "answer": "guess", "confidence": 0.0}
  ]
}

Rules:
- One object per question, same tid as given.
- answer is a short noun phrase or verb phrase. Never leave it empty. Never refuse.
- Guess even when you are unsure. A guess is required for every tid.
- Do not say you cannot answer. Do not mention missing video.
- confidence 0..1 = how much better than a coin flip your guess feels.
- Do not explain. JSON only.
"""

BATCH_OPEN_GUESS_USER = """\
Condition: {condition}
Questions:
{questions}
Guess every one. JSON only.
"""
