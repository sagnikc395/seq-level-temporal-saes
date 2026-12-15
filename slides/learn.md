# Speaking notes — slides 1–3 (Sagnik)

Companion to `SPEAKER_NOTES.md`, which is the evidence; this is the words.
Slide numbers are frames in `main.tex`: 1 title, 2 "Three stages, and the
control each one needs", 3 "Prior temporal SAEs put time in the loss or in a
decay". Budget 1:15 of the four minutes, then hand to Deepesh.

## Slide 1 — title, the hook (~15s)

> We look for a behavior one token at a time. One position, one direction, one
> probe. But what if a behavior isn't *in* any one token — what if it's spread
> across a few of them? That's the question all three stages ask.

*(Beat. Then click.)*

## Slide 2 — three stages, three controls (~25s)

Read the table down the rows: **idea → confound → control**, three times. Don't
read the cells aloud; say the control, because that's the column they can't
skim fast enough.

> Three stages: measure, steer, discover.
>
> **Measure.** We probe a behavior — an open quote, an open bracket — from four
> tokens in a row instead of one. A gain says the information was spread over
> those tokens. But four tokens is also four times the parameters, so the
> control keeps the best single token and fills the other three from an
> unrelated document.
>
> **Steer.** Now we write to the model's state instead of reading from it: one
> direction repeated at four positions, against four position-specific
> directions. Four edits is also a bigger edit, so every arm carries the same
> total norm.
>
> **Discover.** We drop the labels and train a sparse autoencoder whose features
> can span four tokens. A four-token feature writes to four positions, so we
> give it a quarter as many features and the writes per token match.
>
> Every stage has a confound that is just "more capacity". Every stage has a
> control that removes it.

## Slide 3 — how ours differs from prior temporal SAEs (~35s)

The one line to land: **prior work changes how the code is selected; we change
the shape of what gets written.** Walk the "Dictionary element" column, not the
whole table.

> Two recent SAEs already model time, and we differ from both in the same way.
>
> **T-SAE** keeps a token-local dictionary and adds a contrastive term to the
> loss, pushing a feature to recur on adjacent tokens. The time is in the loss,
> not the dictionary.
>
> **Persistent SAE** gives each feature its own decay — but the recurrence is
> diagonal, so a feature only ever writes along its own direction. It's one
> direction held and faded.
>
> In both, a learned atom is still a single direction in R^768.
>
> **Ours** makes the dictionary element itself a four-step motif — a direction
> that *changes* from step to step. Persistence is then the special case where
> all four steps point the same way, and at K equals one we reduce exactly to
> BatchTopK. That identity is a test we gate on.

Hand off: *"Deepesh will take the reconstruction numbers."*

## Anchors if I blank

- Slide 2: **idea → confound → control**, three times.
- Slide 3: **loss / decay / motif**, then "persistence is a special case, K=1 is
  BatchTopK".

Those six words carry both slides.

## Likely questions on my slides

- *Why K=4?* It's the window Stage 1 probes, so all three stages share one K.
  `K_max` sets the burn-in; metrics only ever live on positions 14–254.
- *Is the K=1 identity actually checked?* Yes — `tests/test_k1_identity.py`
  compares `ConvSAE` at K=1 against an independent dense BatchTopK
  implementation, bit-comparably on the metric positions.
- *Is the encoder causal?* At inference yes, via one global threshold θ.
  Training-time BatchTopK pools across the batch, so training is not causal;
  `tests/test_causality.py` covers both paths, with a non-causal counter-test.
- *Isn't the Conv-SAE just a bigger model?* That's the Discover control:
  `n_atoms = 16384 // K` and `k = 20 / K`, so effective L0 and writes per token
  match the baseline within ±10% or the run aborts.

## The dictionary, said plainly (for the slide-2 claim)

The whole slide rests on one word, and it's the word nobody in the room has to
define out loud: **dictionary**. If "dictionary element" doesn't land, the
sentence "we make the element itself a four-step motif" is just noise. So have
one plain-English version ready.

> A sparse autoencoder factors an activation into a few named pieces. The
> dictionary is the list of pieces it's allowed to use; an *element* — an atom —
> is one entry in that list. Reconstruction is "pick five entries, scale them,
> add them up".

In every token-level SAE, an entry is **one vector in R^768**, written at **one
position**. Firing feature *m* at token *t* means: add `z_m[t] · d_m` to what you
reconstruct at *t*. That is the shape prior work never changes:

- **T-SAE** keeps the entry a vector and adds a loss term that rewards the same
  entry firing again at *t+1*. The dictionary is untouched; what changes is
  which entries get selected together.
- **Persistent SAE** keeps the entry a vector and attaches a decay λ_j, so the
  entry keeps being written at *t+1*, *t+2*, … with shrinking weight. Still one
  direction — the recurrence is diagonal, so feature *j*'s state can only ever
  leave along feature *j*'s own column. One direction, held and faded.

Ours changes the entry. An element is a **4×768 matrix**: four vectors in
order, not one. Firing it once at *t* writes `D_m[0]` at *t*, `D_m[1]` at *t+1*,
`D_m[2]` at *t+2*, `D_m[3]` at *t+3* —

> x̂[t] = b + Σ_m Σ_{τ<4} z_m[t−τ] · D_m[τ]

so one firing lays down a short trajectory instead of a point. The four slices
are independent vectors, which is the entire claim: the direction is allowed to
**change** from step to step. Set all four collinear and you've rebuilt a
persistent feature; set K=1 and you've rebuilt BatchTopK exactly.

### Why this is a real constraint and not bookkeeping

The obvious objection is that a token-level SAE can represent a four-step
pattern anyway — use four features, one per step. True, and that's the point:
nothing ties those four together. The pattern exists only in the *co-occurrence
statistics of the code*, so you have to go looking for it, and the dictionary
itself never tells you it's there. Put the motif in the atom and the structure
is an object you can read off the weights — which is also what makes us
falsifiable: if every learned kernel turns out collinear, the capacity went
unused and Persistent SAE's shape was enough (`eval/motifs.py:taxonomy`).

### Three sentences, if that's all there's time for

1. A dictionary entry in every prior SAE is one direction written at one token.
2. Ours is four directions written at four consecutive tokens, in order.
3. Holding one direction and reducing to BatchTopK are both special cases of
   that, so the hypothesis class strictly contains theirs inside a 4-token
   window — and stops dead at 4, where theirs doesn't.

### The price, if asked

Four slices per atom is four times the parameters per atom, so at matched
parameter count we get 4,096 atoms against 16,384. A quarter of the dictionary,
buying expressive atoms we may not need at every position — and the most likely
reason Conv-SAE reconstructed less (77.6% vs 87.4% held-out FVE at matched
writes).
