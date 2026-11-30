# T-017 item bank check: independent second rater

- Date: 2026-11-29. Rater: Claude (Opus 5.5) agent, which did not build the banks. **A model-based second rater, not a human one.**
- Scope: every row of `data/items/categories.csv`, `data/items/animals.csv` and `data/items/countries.csv` (`numbers.csv` and `words.csv` are rule-based and were skipped, as instructed). Nothing tracked was edited.
- Criteria: an item should be a clear, typical, unambiguous member of its category (or have correct attributes). Flags mark items that could make a categorisation prompt wrong or ambiguous, not stylistic preferences.
- Severity: **wrong** = factually mislabelled, or clearly a member of another category; **ambiguous** = reasonable people would disagree, or the word's main sense is something else (often a sense that belongs to another bank category); **minor** = correct but obscure, or a weak overlap worth knowing about.
- "Main sense" calls are the rater's judgment of general English usage, not corpus counts. Where US and UK English differ, that is noted.
- `conf` is the bank's current confidence. Main analyses use `min_confidence: high` for Exp 1 and countries, and **`medium` for animals** (configs/prompts/exp2_*.yaml), so medium-confidence animal items do enter Exp 2.
- `2B knowledge` is a cross-reference added after rating: the item's `pass` in `data/items/knowledge_qwen3.5-2b-base.parquet` (the zero-shot filter, D-020) for the relevant attribute. Main prompt sets apply this filter, so a FAIL item is already excluded from those runs; a pass item enters them.

## Counts

| File | Items checked | Flagged | wrong | ambiguous | minor |
|---|---|---|---|---|---|
| categories.csv | 970 | 104 | 2 | 46 | 56 |
| animals.csv | 96 | 21 | 0 | 6 | 15 |
| countries.csv | 84 | 4 | 0 | 1 | 3 |
| **total** | 1150 | 129 | 2 | 53 | 74 |

All 48 wrong/ambiguous flags in categories.csv are on items currently marked `high`, so they enter the main Exp 1 analyses unless the knowledge filter removes them; 39 of the 48 pass that filter for Qwen3.5-2B. The 6 ambiguous animals flags are all `medium` items in the domestic-bird cell, which Exp 2 uses.

I found **no misspellings and no exact duplicates** in any of the three files, and **no factual errors** in the animals class labels or in any country's continent or coast label.

## categories.csv (Exp 1)

Sorted by severity, then by category order in the bank.

| # | item | category | conf | 2B knowledge | problem | suggested fix | severity |
|---|---|---|---|---|---|---|---|
| 1 | mouse pad | device | high | pass | Not an (electronic) device: a passive mat. The knowledge check calls the category "electronic device". Also contains the mammal item "mouse". | drop | **wrong** |
| 2 | forest | landform | high | pass | An area of trees (vegetation), not a landform; tied to the tree category, so tree-vs-landform pairs are compromised. | drop | **wrong** |
| 3 | jaguar | mammal | high | pass | Also the car maker Jaguar; vehicle is a bank category. | medium | **ambiguous** |
| 4 | swallow | bird | high | pass | The verb ("to swallow") is the dominant sense. The bank marks duck and fly medium for the same reason. Matters most for no-demo (neutral) representations. | medium | **ambiguous** |
| 5 | pike | fish | high | pass | Also a polearm weapon (cf. halberd, lance, spear under weapon). | medium | **ambiguous** |
| 6 | perch | fish | high | pass | Main sense is a bird's perch / the verb "to perch", which links it to the bird category. | medium | **ambiguous** |
| 7 | silverfish | insect | high | FAIL | Name suggests a fish. Under the Qwen3.5-2B tokenizer its last subtoken (the query_item position) is the same "fish" token as goldfish/swordfish, so in fish-vs-insect pairs it is confounded. | medium | **ambiguous** |
| 8 | cricket | insect | high | pass | The sport is the dominant sense in much of English. The bank marks squash medium for "also a sport". | medium | **ambiguous** |
| 9 | komodo | reptile | high | pass | "Komodo" alone is the island (a proper noun); the animal is the Komodo dragon. | relabel to "komodo dragon", or drop | **ambiguous** |
| 10 | garlic | vegetable | high | pass | Commonly treated as a herb/seasoning; herb is a bank category. | medium | **ambiguous** |
| 11 | fennel | vegetable | high | pass | Both a bulb vegetable and a herb (fronds, seed). | medium | **ambiguous** |
| 12 | chestnut | tree | high | pass | Main sense is the edible nut (and a colour), not the tree; reads as food in fruit/vegetable-vs-tree pairs. | medium | **ambiguous** |
| 13 | walnut | tree | high | FAIL | Main sense is the edible nut, then the timber; reads as food in fruit/vegetable-vs-tree pairs. | medium | **ambiguous** |
| 14 | magnolia | tree | high | pass | Commonly thought of as a flower (a flowering tree); flower is a bank category. | medium | **ambiguous** |
| 15 | hemlock | tree | high | pass | Main sense is poison hemlock (a herbaceous plant), not the hemlock tree. | medium | **ambiguous** |
| 16 | lavender | flower | high | pass | Equally a herb (culinary/aromatic) and a colour; herb is a bank category. | medium | **ambiguous** |
| 17 | pie | dessert | high | pass | Savoury pies (meat pie, pot pie) are dishes; dish is a bank category. | medium | **ambiguous** |
| 18 | muffin | dessert | high | pass | A breakfast/snack baked good. The bank marks pancake and waffle medium as "breakfast rather than dessert". | medium | **ambiguous** |
| 19 | crumble | dessert | high | pass | The verb is the dominant sense; the dessert sense is mainly British. | medium | **ambiguous** |
| 20 | trifle | dessert | high | FAIL | Main sense is "a trivial thing" / "a trifle odd"; the dessert sense is mainly British. | medium | **ambiguous** |
| 21 | sake | drink | high | pass | Main English sense is "for the sake of". | medium | **ambiguous** |
| 22 | casserole | dish | high | pass | Also the cooking vessel (casserole dish); kitchenware is a bank category. | medium | **ambiguous** |
| 23 | subway | vehicle | high | pass | Names a rail system, not a vehicle (UK: a pedestrian underpass; also a restaurant chain). | medium | **ambiguous** |
| 24 | saw | tool | high | pass | Overwhelmingly the past tense of "see". | medium | **ambiguous** |
| 25 | axe | tool | high | FAIL | Equally a weapon (battle-axe); weapon is a bank category. | medium | **ambiguous** |
| 26 | wardrobe | furniture | high | pass | Also a person's collection of clothes; clothing is a bank category. | medium | **ambiguous** |
| 27 | bureau | furniture | high | FAIL | Main sense is an office or agency (FBI, travel bureau). The furniture sense differs between US (chest of drawers) and UK (writing desk). | medium | **ambiguous** |
| 28 | vanity | furniture | high | FAIL | Main sense is excessive pride. | medium | **ambiguous** |
| 29 | ottoman | furniture | high | pass | Main sense is the Ottoman Empire. | medium | **ambiguous** |
| 30 | stiletto | footwear | high | pass | Originally, and still, a dagger; weapon is a bank category. | medium | **ambiguous** |
| 31 | wader | footwear | high | pass | Singular "wader" is a wading bird (British usage); the footwear is "waders". | drop (or medium) | **ambiguous** |
| 32 | knife | kitchenware | high | pass | Also a typical weapon and tool; weapon and tool are bank categories. | medium | **ambiguous** |
| 33 | jug | kitchenware | high | pass | Equally a container (cf. jar, bottle, flask under container). The build script sets it high on purpose; I disagree. | medium | **ambiguous** |
| 34 | machete | weapon | high | pass | Primarily a cutting tool for vegetation; tool is a bank category. | medium | **ambiguous** |
| 35 | slingshot | weapon | high | pass | Usually a children's toy; toy is a bank category. | medium | **ambiguous** |
| 36 | marble | toy | high | FAIL | Main singular sense is the stone (sculpture, countertops); the toy is usually "marbles". Close to the gem category. | medium | **ambiguous** |
| 37 | jigsaw | toy | high | pass | Also a power saw; tool is a bank category. | medium | **ambiguous** |
| 38 | skateboard | toy | high | pass | Sports equipment / personal transport; the similar scooter is under vehicle. | medium | **ambiguous** |
| 39 | keyboard | device | high | pass | Also a musical instrument; instrument is a bank category. | medium | **ambiguous** |
| 40 | turquoise | gem | high | pass | The colour sense is probably dominant. The bank marks violet, orange and lime medium for "also a colour". | medium | **ambiguous** |
| 41 | river | landform | high | pass | A body of water, not a landform (the knowledge check asks "a kind of landform"). | keep and rename the category to "geographical feature" in category_names, or medium | **ambiguous** |
| 42 | lake | landform | high | pass | A body of water, not a landform. | as river | **ambiguous** |
| 43 | ocean | landform | high | FAIL | A body of water, not a landform. | as river | **ambiguous** |
| 44 | lagoon | landform | high | pass | A body of water, not a landform. | as river | **ambiguous** |
| 45 | meadow | landform | high | pass | A vegetation type (grassland), not a landform. | medium | **ambiguous** |
| 46 | sodium | metal | high | pass | Chemically a metal, but the everyday sense is salt / dietary sodium; not a typical metal. | medium | **ambiguous** |
| 47 | potassium | metal | high | FAIL | Chemically a metal, but the everyday sense is a dietary nutrient; not a typical metal. | medium | **ambiguous** |
| 48 | calcium | metal | high | pass | Chemically a metal, but the everyday sense is a dietary mineral (bones, milk); not a typical metal. | medium | **ambiguous** |
| 49 | flounder | fish | high | pass | The verb "to flounder" is common. | keep | **minor** |
| 50 | mullet | fish | high | pass | The hairstyle sense is salient. | keep | **minor** |
| 51 | whiting | fish | high | pass | Obscure outside the UK. | keep | **minor** |
| 52 | bream | fish | high | pass | Obscure. | keep | **minor** |
| 53 | gharial | reptile | high | pass | Obscure. | keep | **minor** |
| 54 | tuatara | reptile | high | pass | Obscure. | keep | **minor** |
| 55 | kohlrabi | vegetable | high | pass | Obscure. | keep | **minor** |
| 56 | mahogany | tree | high | pass | Main sense is the timber (and a colour). | keep | **minor** |
| 57 | teak | tree | high | pass | Main sense is the timber. | keep | **minor** |
| 58 | lilac | flower | high | pass | A shrub; also a colour. | keep | **minor** |
| 59 | cilantro | herb | high | pass | Same plant as coriander; a demo and a query can share a referent. | keep one of the two | **minor** |
| 60 | coriander | herb | high | pass | Same plant as cilantro. | keep one of the two | **minor** |
| 61 | sorrel | herb | high | FAIL | Also a leafy vegetable and a horse colour; fairly obscure. | keep | **minor** |
| 62 | chervil | herb | high | pass | Obscure. | keep | **minor** |
| 63 | lovage | herb | high | pass | Obscure. | keep | **minor** |
| 64 | borage | herb | high | pass | Obscure. | keep | **minor** |
| 65 | souffle | dessert | high | pass | Savoury soufflés (cheese) are common. | keep | **minor** |
| 66 | tart | dessert | high | pass | Savoury tarts exist; the adjective "tart" (sour) is common. | keep | **minor** |
| 67 | fudge | dessert | high | pass | Confectionery rather than dessert; also the verb "to fudge". | keep | **minor** |
| 68 | toffee | dessert | high | pass | Confectionery rather than dessert. | keep | **minor** |
| 69 | mead | drink | high | pass | Archaic/obscure drink. | keep | **minor** |
| 70 | rocket | vehicle | high | pass | Also a weapon (cf. missile, torpedo under weapon). The space-vehicle sense dominates. | keep | **minor** |
| 71 | caravan | vehicle | high | pass | UK: a towed trailer home; US: a group of travellers. | keep | **minor** |
| 72 | trolley | vehicle | high | pass | UK: a shopping cart; US: a streetcar. | keep | **minor** |
| 73 | ladder | tool | high | pass | Equipment rather than a tool. | keep | **minor** |
| 74 | stapler | tool | high | pass | An office supply rather than a tool. | keep | **minor** |
| 75 | awl | tool | high | pass | Obscure. | keep | **minor** |
| 76 | credenza | furniture | high | pass | Obscure. | keep | **minor** |
| 77 | chaise | furniture | high | pass | Obscure on its own ("chaise longue"); also a carriage. | keep | **minor** |
| 78 | divan | furniture | high | pass | Obscure. | keep | **minor** |
| 79 | clog | footwear | high | FAIL | The verb "to clog" is common. | keep | **minor** |
| 80 | flipflop | footwear | high | FAIL | Usual spelling is "flip-flop"; also "a reversal of position". | keep | **minor** |
| 81 | galosh | footwear | high | pass | Obscure; usually plural "galoshes". | keep | **minor** |
| 82 | espadrille | footwear | high | pass | Obscure. | keep | **minor** |
| 83 | harpoon | weapon | high | pass | A hunting/fishing implement as much as a weapon. | keep | **minor** |
| 84 | catapult | weapon | high | pass | In British English, a slingshot (toy). | keep | **minor** |
| 85 | halberd | weapon | high | pass | Obscure. | keep | **minor** |
| 86 | dollhouse | toy | high | pass | Under Qwen3.5-2B its last subtoken is "house" (a building item). Clearly a toy. | keep | **minor** |
| 87 | kite | toy | high | pass | Also a bird of prey (bird category). The toy sense dominates. | keep | **minor** |
| 88 | teddy | toy | high | FAIL | Usually "teddy bear"; "teddy" alone is also a garment. | keep, or "teddy bear" | **minor** |
| 89 | yoyo | toy | high | pass | Usual spelling is "yo-yo". | keep | **minor** |
| 90 | router | device | high | FAIL | Also a woodworking power tool (tool category). The network sense dominates. | keep | **minor** |
| 91 | tablet | device | high | FAIL | Also a pill. | keep | **minor** |
| 92 | temple | building | high | pass | Also a body part (side of the head). The building sense dominates. | keep | **minor** |
| 93 | apartment | building | high | FAIL | A unit within a building rather than a building. | keep | **minor** |
| 94 | hamper | container | high | pass | The verb "to hamper" is common. | keep | **minor** |
| 95 | dew | weather | high | pass | A condensation deposit rather than weather; the bank marks rainbow medium. | keep, or medium | **minor** |
| 96 | obsidian | gem | high | FAIL | Volcanic glass, not a gemstone; the bank marks amber medium for the analogous reason. | medium (consistency) | **minor** |
| 97 | quartz | gem | high | pass | A common rock-forming mineral; a gem only in some varieties. | keep | **minor** |
| 98 | lapis | gem | high | pass | A clipping of "lapis lazuli". | keep | **minor** |
| 99 | peridot | gem | high | pass | Obscure. | keep | **minor** |
| 100 | zircon | gem | high | pass | Obscure. | keep | **minor** |
| 101 | prairie | landform | high | pass | A grassland, though plains count as landforms. | keep | **minor** |
| 102 | iron | metal | high | FAIL | Also the clothes iron, a household appliance (device). The metal sense dominates. | keep | **minor** |
| 103 | lithium | metal | high | pass | Everyday sense is batteries/medication; a less typical metal (cf. sodium). | keep | **minor** |
| 104 | magnesium | metal | high | pass | Everyday sense is a supplement; a less typical metal (cf. sodium). | keep | **minor** |

### Effect on high-confidence counts per category

If every wrong/ambiguous item above is dropped or set to medium, the high-confidence counts change as follows (only categories that change are listed). configs/domains.yaml sets `min_items_per_category: 20`, and at `high` footwear (14), herb (16), metal (18), toy (19) are already below 20.

| category | high now | high after | removed |
|---|---|---|---|
| mammal | 44 | 43 | jaguar |
| bird | 40 | 39 | swallow |
| fish | 35 | 33 | perch, pike |
| insect | 31 | 29 | cricket, silverfish |
| reptile | 20 | 19 | komodo |
| vegetable | 33 | 31 | garlic, fennel |
| tree | 32 | 28 | chestnut, walnut, hemlock, magnolia |
| flower | 34 | 33 | lavender |
| dessert | 27 | 23 | pie, muffin, trifle, crumble |
| drink | 28 | 27 | sake |
| dish | 27 | 26 | casserole |
| vehicle | 35 | 34 | subway |
| tool | 27 | 25 | saw, axe |
| furniture | 30 | 26 | wardrobe, ottoman, bureau, vanity |
| footwear | 14 | 12 | stiletto, wader |
| kitchenware | 28 | 26 | knife, jug |
| weapon | 28 | 26 | slingshot, machete |
| toy | 19 | 16 | marble, jigsaw, skateboard |
| device | 25 | 23 | keyboard, mouse pad |
| gem | 21 | 20 | turquoise |
| landform | 29 | 23 | river, lake, ocean, forest, meadow, lagoon |
| metal | 18 | 15 | sodium, potassium, calcium |

### Category-level observations (not counted as item flags)

1. **Footwear is a subset of clothing.** In clothing-vs-footwear pairs, every footwear item is arguably also clothing. This is about the category design, not individual items.
2. **Names the knowledge check uses (`category_names` in configs/domains.yaml) don't fit some items.** "cooked dish": salad, sandwich and sushi aren't cooked. "kitchen utensil": plate, bowl, cup, mug, saucer, platter, teapot, jug and pitcher are tableware or vessels, not utensils. "landform": the bodies of water and forest/meadow flagged above. "electronic device": mouse pad. The zero-shot filter may wrongly drop valid items, or the question may be unfair, because of the wording rather than the item.
3. **Device vs kitchenware:** toaster, blender, microwave, dishwasher and refrigerator are kitchen appliances, and an electric kettle (under kitchenware) is the same kind of object. They are defensible under "electronic device" vs "kitchen utensil", so they are not flagged, but this hard pair is noisier than most.
4. **Container vs kitchenware:** jar, bottle, flask and canister (container) vs jug, pitcher, teapot and kettle (kitchenware) are similar vessels. Only jug is flagged.
5. **Tool vs weapon vs kitchenware:** axe, machete and knife are flagged. Cleaver, harpoon and pitchfork overlap more weakly and are not flagged (harpoon is listed as minor).
6. **Compound last subtokens (Qwen3.5-2B, arrow template).** A scan of every multi-token item for a last subtoken that is itself an item in another category found silverfish → "fish" (flagged), dollhouse → "house" (minor), and buttercup → "cup", pitchfork → "fork", wardrobe → "robe" (not flagged for this). Other hits (robin → "bin", toucan → "can", magpie → "pie", spear → "pear", elbow → "bow", toaster → "aster", currant/accountant → "ant", frisbee → "bee", goulash → "ash", ladder → "adder", bowl → "owl", xylophone → "phone") are sub-word fragments and probably harmless. hotdog → "dog" is already medium.
7. **Botanical fruits under vegetable** (cucumber, eggplant, zucchini, okra, squash) are not flagged: the culinary category is clear, and the bank already excludes tomato, avocado and pumpkin.
8. **Stale-looking notes are not errors.** Notes such as "also listed under device" (monitor) or "also listed under body part" (palm, heel, chest) record dedup clashes in `build_categories()`: the second listing was dropped and the first set to low. They are correct.
9. Mixed US/UK spellings (theater, aluminum, vise, pajamas vs sabre, omelette) are not flagged.

## animals.csv (Exp 2)

All 96 rows checked. **Class (mammal/bird): no errors.** Domestication: no outright errors, but six medium-confidence domestic birds are ambiguous. Because animals runs at `min_confidence: medium`, they are in the Exp 2 analyses.

| # | item | class | domestication | conf | 2B knowledge (domestication) | problem | suggested fix | severity |
|---|---|---|---|---|---|---|---|---|
| 1 | pigeon | bird | domestic | medium | pass | The typical referent is the feral city pigeon, which most people call wild; domestic pigeons (racing, fancy) are niche. | low (exclude) | **ambiguous** |
| 2 | duck | bird | domestic | medium | pass | Wild ducks (mallards) are as typical as farm ducks; also a verb. | low (exclude) | **ambiguous** |
| 3 | goose | bird | domestic | medium | pass | Wild geese (e.g. Canada goose) are as typical as farm geese. | low (exclude) | **ambiguous** |
| 4 | quail | bird | domestic | medium | FAIL | The typical referent is a wild game bird; farmed quail are niche. | low (exclude), or relabel wild | **ambiguous** |
| 5 | duckling | bird | domestic | medium | pass | As much the young of wild ducks as of farm ducks; not a species. | low (exclude) | **ambiguous** |
| 6 | chick | bird | domestic | medium | pass | The young of any bird species; the slang sense (a young woman) is common. | low (exclude) | **ambiguous** |
| 7 | swallow | bird | wild | high | FAIL | The verb is the dominant sense; within an all-animal prompt the bird reading is likely. | keep (or medium, to match the categories.csv fix) | **minor** |
| 8 | jaguar | mammal | wild | high | pass | Car brand; this domain has no vehicle category. | keep | **minor** |
| 9 | llama | mammal | domestic | high | pass | Correctly domestic, but lay intuition may say exotic or wild. | keep | **minor** |
| 10 | ferret | mammal | domestic | high | pass | The black-footed ferret is a wild species; the typical referent is the pet. | keep | **minor** |
| 11 | cockatiel | bird | domestic | high | pass | Common in the wild in Australia; comparable to parakeet, which is medium. | keep, or medium for consistency | **minor** |
| 12 | lovebird | bird | domestic | medium | pass | "Lovebirds" also means a couple; the pet is the typical referent. | keep | **minor** |
| 13 | hen | bird | domestic | high | pass | Same species as chicken (also rooster, chick): a demo and query in one prompt can be the same animal. | keep; consider one form per species, or never pairing same-species demo/query | **minor** |
| 14 | rooster | bird | domestic | high | pass | Same species as chicken. | as hen | **minor** |
| 15 | puppy | mammal | domestic | medium | FAIL | Same species as dog (also poodle). | as hen | **minor** |
| 16 | poodle | mammal | domestic | medium | pass | Same species as dog. | as hen | **minor** |
| 17 | kitten | mammal | domestic | medium | pass | Same species as cat. | as hen | **minor** |
| 18 | bull | mammal | domestic | medium | pass | Same species as cow (also ox). | as hen | **minor** |
| 19 | ox | mammal | domestic | high | pass | Same species as cow. | as hen | **minor** |
| 20 | pony | mammal | domestic | high | pass | Same species as horse. | as hen | **minor** |
| 21 | parakeet | bird | domestic | medium | pass | In US English "parakeet" is the budgie, which is also in this cell. | as hen | **minor** |

### Thin cell: domestic birds (read in full)

16 rows: chicken (high), hen (high), rooster (high), turkey (medium), canary (high), budgie (high), parakeet (medium), cockatiel (high), goose (medium), duck (medium), quail (medium), peacock (low), lovebird (medium), pigeon (medium), chick (medium), duckling (medium).

- The six high items (chicken, hen, rooster, canary, budgie, cockatiel) are correctly domestic. Three of them are the same species (chicken, hen, rooster), so the high cell has four distinct species.
- Of the nine medium items Exp 2 uses, I would keep turkey, parakeet and lovebird. I would exclude pigeon, duck, goose, quail, duckling and chick (table above). That leaves 9 usable items (6 high + 3 medium) and only 6 distinct species: chicken, canary, budgerigar (budgie and parakeet), cockatiel, turkey, lovebird.
- peacock (low) is correctly excluded.
- The wild-bird medium items (finch, ostrich, emu) and the medium mammals (poodle, puppy, kitten, bull, bison) have correct labels.

## countries.csv (Exp 2)

All 84 rows checked. **Continent and coast labels are factually correct for every row.** Transcontinental countries (Russia, Turkey, Georgia, Azerbaijan, Armenia, Cyprus, Egypt) are absent, which avoids the main disputes. Kazakhstan (transcontinental, Caspian-only) is correctly medium.

| # | item | continent | coast | conf | 2B knowledge (continent / coast) | problem | suggested fix | severity |
|---|---|---|---|---|---|---|---|---|
| 1 | Macedonia | Europe | landlocked | medium | FAIL / pass | Besides the name change (North Macedonia), "Macedonia" is also the Greek region, which is coastal, so the coast label is ambiguous. | keep medium (already excluded at min_confidence high) | **ambiguous** |
| 2 | Slovenia | Europe | coastal | high | pass / pass | Coastline about 47 km, shorter than Iraq's (marked medium for "very short coastline"); many people think Slovenia is landlocked. The label is correct. | keep, or medium for consistency with Iraq/Jordan | **minor** |
| 3 | Indonesia | Asia | coastal | high | pass / pass | Transcontinental under some definitions (Western New Guinea lies on the Australian shelf / Oceania). Conventionally Asia. | keep | **minor** |
| 4 | Israel | Asia | coastal | high | FAIL / pass | Geographically Western Asia, but plays in European bodies (UEFA, Eurovision), which may pull a model toward Europe. | keep | **minor** |

### Thin cell: Asia-landlocked (read in full)

10 rows: Mongolia (high), Nepal (high), Bhutan (high), Laos (high), Afghanistan (high), Kyrgyzstan (high), Tajikistan (high), Turkmenistan (medium), Uzbekistan (high), Kazakhstan (medium).

- All ten are correctly Asian and landlocked. The eight high items are textbook cases (Uzbekistan is doubly landlocked).
- Turkmenistan and Kazakhstan (Caspian-only coastlines) are correctly medium under the stated convention (Caspian coast counts as landlocked).
- Other notes: the medium items (England, Scotland, Wales, Kosovo, Vatican, Korea, Iraq, Jordan, Taiwan) are reasonably marked. Monaco and San Marino are high while the Vatican is medium for "city-state", a slight inconsistency that doesn't affect any label. The 12 Middle Eastern items (Iran, Iraq, Israel, Lebanon, Syria, Jordan, Saudi Arabia, Yemen, Oman, Qatar, Kuwait, Bahrain) are geographically Asia, though lay usage sometimes treats the "Middle East" as separate from Asia; that applies to the whole Asia-coastal cell, not to particular items.

## Limitations

- This is a single model-based rater, not a human one, and not a THINGS/McRae cross-check. Polysemy and "main sense" calls are judgments, not corpus frequencies.
- The knowledge-filter column comes from the existing parquet. It was looked up only after the flags were chosen, and it was not used to choose them.
