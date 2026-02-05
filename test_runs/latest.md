# RAG vs Graph RAG: Comparison Test Results

**Date:** 2026-02-06 01:39:28

## Summary

| Metric | Traditional RAG | Graph RAG |
|--------|-----------------|-----------|
| Chunks indexed | 943 | - |
| Vector dimension | 384 | - |
| Entities | - | 164 |
| Relationships | - | 136 |

## How Each Approach Works

### Traditional RAG
```
Query → Embed query → Find similar chunks (cosine similarity) → Send to LLM
```

### Graph RAG
```
Query → Extract entities (LLM) → Match in graph → Traverse relationships
      → Get connected entities → Retrieve linked chunks → Send to LLM
```

---

## Test Results

### Test 1: What is the Ageing Potion?

**Type:** simple | **Expected:** Traditional RAG should handle this well

#### Traditional RAG

**Answer:** The Ageing Potion is a potion that temporarily ages the drinker. It is characterized by its green color and is classified as having an advanced difficulty level. The known ingredients for the Ageing Potion are newt spleens and bananas [1].

**Retrieved Context (via vector similarity):**

1. **Potions.csv** (similarity: 0.568)
   > ﻿Name: Ageing Potion
Known ingredients: Newt spleens , Bananas
Effect: Ages drinker temporarily
Characteristics: Green
Difficulty level: Advanced

﻿Name: Amortentia
Effect: Love Potion that causes a p...

2. **Potions.csv** (similarity: 0.519)
   > ﻿Name: Polyjuice Potion
Known ingredients: Lacewing flies (stewed 21 days), Leeches, Powdered bicorn horn, Knotgrass, Fluxweed (picked at full moon), Shredded Boomslang skin, A bit of the person one w...

3. **Potions.csv** (similarity: 0.509)
   > ﻿Name: Emerald Potion
Known ingredients: Emerald green in colour, Glows phosphorescently
Effect: Induces fear, delirium, intense stomach pain and extreme thirst in the drinker

﻿Name: Elixir of Life
K...

**Stats:** 2.347s total, 643 tokens

#### Graph RAG

**Answer:** The Ageing Potion is a potion that temporarily ages the drinker. It is characterized by its green color and is classified as advanced in difficulty. The potion contains two known ingredients: newt spleens and bananas.

**Step 1 - Entities extracted:** ['Ageing Potion']

**Step 2 - Matched in graph:** ['ageing potion']

**Step 3 - Relationships found:**
- `ageing potion --[contains]--> newt spleens`
- `ageing potion --[contains]--> bananas`
- `ageing potion --[contains]--> newt spleens`
- `ageing potion --[contains]--> bananas`

**Step 4 - Retrieved chunks:**
1. **Potions.csv**
   > ﻿Name: Ageing Potion
Known ingredients: Newt spleens , Bananas
Effect: Ages drinker temporarily
Characteristics: Green
Difficulty level: Advanced

﻿Name: Amortentia
Effect: Love Potion that causes a p...

**Stats:** 2.105s total, 303 tokens

---

### Test 2: What are the ingredients in Amortentia?

**Type:** simple | **Expected:** Both should work

#### Traditional RAG

**Answer:** The context does not provide the ingredients for Amortentia. It only mentions its effect, characteristics, and difficulty level [2].

**Retrieved Context (via vector similarity):**

1. **Potions.csv** (similarity: 0.504)
   > ﻿Name: Invigoration Draught
Known ingredients: Alihotsy leaves, Dried billywig stings, Peppermint, Stewed Mandrake, Infusion of Wormwood,
Honeywater, Vervain, infusion, Scurvy grass, Lovage
Effect: En...

2. **Potions.csv** (similarity: 0.501)
   > ﻿Name: Ageing Potion
Known ingredients: Newt spleens , Bananas
Effect: Ages drinker temporarily
Characteristics: Green
Difficulty level: Advanced

﻿Name: Amortentia
Effect: Love Potion that causes a p...

3. **Potions.csv** (similarity: 0.484)
   > ﻿Name: Laxative Potion
Known ingredients: Two scrumples of an unknown ingredient, An ingredient used in a furnace, Agrimonia
Effect: Laxative

﻿Name: Love Potion Antidote
Known ingredients: Wiggentree...

**Stats:** 1.382s total, 693 tokens

#### Graph RAG

**Answer:** The document excerpts do not provide specific information about the ingredients in Amortentia. It only mentions its effect, characteristics, and difficulty level. Therefore, I cannot answer your question regarding the ingredients in Amortentia based on the provided context.

**Step 1 - Entities extracted:** ['Amortentia']

**Step 2 - Matched in graph:** ['amortentia']

**Step 3 - Relationships found:**
- `amortentia --[counters]--> veritaserum`
- `amortentia --[counters]--> veritaserum`

**Step 4 - Retrieved chunks:**
1. **Potions.csv**
   > ﻿Name: Ageing Potion
Known ingredients: Newt spleens , Bananas
Effect: Ages drinker temporarily
Characteristics: Green
Difficulty level: Advanced

﻿Name: Amortentia
Effect: Love Potion that causes a p...

2. **Potions.csv**
   > ﻿Name: Veritaserum
Effect: Forces drinker to speak the truth
Characteristics: Clear and odourless like water
Difficulty level: Advanced

﻿Name: Weedosoros
Effect: Highly poisonous
Characteristics: Dee...

**Stats:** 2.254s total, 426 tokens

---

### Test 3: What ingredients does the Babbling Beverage contain?

**Type:** relationship | **Expected:** Graph RAG can use contains relationships

#### Traditional RAG

**Answer:** The Babbling Beverage contains the following ingredients: Valerian sprigs, Aconite, and Dittany [1].

**Retrieved Context (via vector similarity):**

1. **Potions.csv** (similarity: 0.682)
   > ﻿Name: Babbling Beverage
Known ingredients: Valerian sprigs, Aconite, Dittany
Effect: Causes the drinker to speak nonsense

﻿Name: Baruffio's Brain Elixir
Known ingredients: Leaping Toadstools, Frog B...

2. **Potions.csv** (similarity: 0.556)
   > ﻿Name: Invigoration Draught
Known ingredients: Alihotsy leaves, Dried billywig stings, Peppermint, Stewed Mandrake, Infusion of Wormwood,
Honeywater, Vervain, infusion, Scurvy grass, Lovage
Effect: En...

3. **Potions.csv** (similarity: 0.509)
   > ﻿Name: Pepperup Potion
Known ingredients: Bicorn horn, Mandrake root
Effect: Warms up the recipient and cures common cold, Steam emits from drinker's ears

**Stats:** 1.223s total, 605 tokens

#### Graph RAG

**Answer:** The Babbling Beverage contains the following ingredients: valerian sprigs, aconite, and dittany. This is supported by both the knowledge graph and the document excerpts.

**Step 1 - Entities extracted:** ['Babbling Beverage']

**Step 2 - Matched in graph:** ['babbling beverage']

**Step 3 - Relationships found:**
- `babbling beverage --[contains]--> valerian sprigs`
- `babbling beverage --[contains]--> aconite`
- `babbling beverage --[contains]--> dittany`
- `babbling beverage --[contains]--> dittany`
- `babbling beverage --[contains]--> aconite`

**Step 4 - Retrieved chunks:**
1. **Potions.csv**
   > ﻿Name: Babbling Beverage
Known ingredients: Valerian sprigs, Aconite, Dittany
Effect: Causes the drinker to speak nonsense

﻿Name: Baruffio's Brain Elixir
Known ingredients: Leaping Toadstools, Frog B...

2. **Potions.csv**
   > ﻿Name: Fergus Fungal Budge
Known ingredients: Onion juice, Jewelweed, Neem oil
Effect: Treats ringworm, fungicide, Potential negative side effects if used by elves

﻿Name: Flesh-Eating Slug Repellent
...

**Stats:** 2.289s total, 451 tokens

---

### Test 4: Which potions use Valerian sprigs?

**Type:** relationship | **Expected:** Graph RAG should excel - requires reverse lookup

#### Traditional RAG

**Answer:** The potion that uses Valerian sprigs is the Forgetfulness Potion, which requires 2 Valerian sprigs as part of its ingredients [5].

**Retrieved Context (via vector similarity):**

1. **Potions.csv** (similarity: 0.515)
   > ﻿Name: Invigoration Draught
Known ingredients: Alihotsy leaves, Dried billywig stings, Peppermint, Stewed Mandrake, Infusion of Wormwood,
Honeywater, Vervain, infusion, Scurvy grass, Lovage
Effect: En...

2. **Potions.csv** (similarity: 0.512)
   > ﻿Name: Blood-Replenishing Potion
Effect: Replenishes lost blood
Characteristics: Dark red in colour

﻿Name: Bruise removal paste
Effect: Heals bruises in an hour
Characteristics: Thick, yellow paste

...

3. **Potions.csv** (similarity: 0.507)
   > ﻿Name: Wit-Sharpening Potion
Known ingredients: Ground scarab beetles, Cut ginger roots, Armadillo bile
Effect: Improves intellect
Characteristics: Purple in colour
Difficulty level: Moderate

﻿Name: ...

**Stats:** 1.79s total, 683 tokens

#### Graph RAG

**Answer:** The potions that use Valerian sprigs are:

1. **Forgetfulness Potion** - Contains 2 Valerian sprigs along with Lethe River Water, Standard Ingredient, and mistletoe berries. It causes memory loss.
2. **Babbling Beverage** - Contains Valerian sprigs along with Aconite and Dittany. It causes the drinker to speak nonsense.

These potions are directly linked to Valerian sprigs as part of their ingredients.

**Step 1 - Entities extracted:** ['potions', 'Valerian sprigs']

**Step 2 - Matched in graph:** ['fake protective potions', 'valerian sprigs']

**Step 3 - Relationships found:**
- `fake protective potions --[contains]--> bubotuber pus`
- `fake protective potions --[contains]--> gravy`
- `fake protective potions --[contains]--> bubotuber pus`
- `fake protective potions --[contains]--> gravy`
- `babbling beverage --[contains]--> valerian sprigs`

**Step 4 - Retrieved chunks:**
1. **Potions.csv**
   > ﻿Name: Fergus Fungal Budge
Known ingredients: Onion juice, Jewelweed, Neem oil
Effect: Treats ringworm, fungicide, Potential negative side effects if used by elves

﻿Name: Flesh-Eating Slug Repellent
...

2. **Potions.csv**
   > ﻿Name: Babbling Beverage
Known ingredients: Valerian sprigs, Aconite, Dittany
Effect: Causes the drinker to speak nonsense

﻿Name: Baruffio's Brain Elixir
Known ingredients: Leaping Toadstools, Frog B...

**Stats:** 3.29s total, 837 tokens

---

### Test 5: What is the effect of Veritaserum?

**Type:** simple | **Expected:** Both should work

#### Traditional RAG

**Answer:** The effect of Veritaserum is to force the drinker to speak the truth [1].

**Retrieved Context (via vector similarity):**

1. **Potions.csv** (similarity: 0.581)
   > ﻿Name: Veritaserum
Effect: Forces drinker to speak the truth
Characteristics: Clear and odourless like water
Difficulty level: Advanced

﻿Name: Weedosoros
Effect: Highly poisonous
Characteristics: Dee...

2. **Potions.csv** (similarity: 0.447)
   > ﻿Name: Ageing Potion
Known ingredients: Newt spleens , Bananas
Effect: Ages drinker temporarily
Characteristics: Green
Difficulty level: Advanced

﻿Name: Amortentia
Effect: Love Potion that causes a p...

3. **Potions.csv** (similarity: 0.394)
   > ﻿Name: Caxambu Style Borborygmus Potion
Effect: Provokes stomach growling

﻿Name: Chelidonium Miniscula
Known ingredients: Dark yellow in colour

﻿Name: Confusing Concoction
Known ingredients: Scurvy ...

**Stats:** 1.025s total, 696 tokens

#### Graph RAG

**Answer:** The effect of Veritaserum is to force the drinker to speak the truth. This is supported by the document excerpt that describes Veritaserum as "forcing the drinker to speak the truth." Additionally, it is noted that Amortentia counters Veritaserum, indicating a relationship where Amortentia can negate the effects of truth-telling induced by Veritaserum.

**Step 1 - Entities extracted:** ['Veritaserum']

**Step 2 - Matched in graph:** ['veritaserum']

**Step 3 - Relationships found:**
- `amortentia --[counters]--> veritaserum`
- `amortentia --[counters]--> veritaserum`

**Step 4 - Retrieved chunks:**
1. **Potions.csv**
   > ﻿Name: Ageing Potion
Known ingredients: Newt spleens , Bananas
Effect: Ages drinker temporarily
Characteristics: Green
Difficulty level: Advanced

﻿Name: Amortentia
Effect: Love Potion that causes a p...

2. **Potions.csv**
   > ﻿Name: Veritaserum
Effect: Forces drinker to speak the truth
Characteristics: Clear and odourless like water
Difficulty level: Advanced

﻿Name: Weedosoros
Effect: Highly poisonous
Characteristics: Dee...

**Stats:** 2.985s total, 457 tokens

---

## Key Takeaways

### When to Use Traditional RAG
- Simple factoid questions
- Keyword-based retrieval is sufficient
- Lower latency requirements
- Simpler setup (no graph building)

### When to Use Graph RAG
- Questions about relationships between entities
- Multi-hop reasoning required
- "Which X is related to Y?" type queries
- Domain has clear entity-relationship structure

### The Key Insight

> **Traditional RAG finds similar text. Graph RAG understands connections.**
