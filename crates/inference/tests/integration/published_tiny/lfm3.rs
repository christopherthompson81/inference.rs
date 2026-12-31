use super::*;

async fn lfm3() -> anyhow::Result<()> {
    let rope = |full: Value, sliding: Value| json!({"rope_parameters": {"full_attention": full, "sliding_attention": sliding}});
    let full = json!({"partial_rotary_factor": 0.5, "rope_theta": 100.0});
    let sliding = json!({"rope_theta": 10_000.0});
    let types = |sliding: &str, full: &str| json!({"layer_types": ["conv", sliding, full, "conv", sliding]});
    check_published(Published {
        name: "lfm3",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"sliding_window": 9}),
            json!({"use_sandwich_norm": false}),
            types("full_attention", "full_attention"),
            types("sliding_attention", "sliding_attention"),
            rope(json!({"rope_theta": 100.0}), sliding.clone()),
            rope(full.clone(), full.clone()),
            rope(
                json!({"partial_rotary_factor": 0.5, "rope_theta": 10_000.0}),
                sliding,
            ),
        ],
    })
    .await
}

#[derive(serde::Deserialize)]
struct BothWays {
    rows: Vec<usize>,
    logits: Vec<Vec<f32>>,
}

const D1_YES: usize = 267;

const D1_NO: usize = 268;

const D1_COLON_BREAK: usize = 269;

// the same in the LFM3-VL fixture
const VL_YES: usize = 269;

const VL_NO: usize = 270;

const VL_COLON_BREAK: usize = 271;

/// `source` written to `path` with its metadata and tensors edited.
fn edited_gguf(
    source: &Path,
    path: &Path,
    edit: impl FnOnce(
        &mut HashMap<String, GgufValue>,
        &mut HashMap<String, QTensor>,
    ) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let mut file = std::fs::File::open(source)?;
    let content = gguf_file::Content::read(&mut file)?;
    let mut metadata: HashMap<_, _> = content.metadata.clone().into_iter().collect();
    let mut tensors = content
        .tensor_infos
        .keys()
        .map(|name| {
            let tensor = content.tensor(&mut file, name, &Device::Cpu)?;
            Ok((name.clone(), tensor))
        })
        .collect::<anyhow::Result<HashMap<_, _>>>()?;
    edit(&mut metadata, &mut tensors)?;
    let metadata: Vec<_> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<_> = tensors.iter().map(|(name, t)| (name.as_str(), t)).collect();
    gguf_file::write(&mut std::fs::File::create(path)?, &metadata, &tensors)?;
    Ok(())
}

/// The tiny LFM3 GGUF with its metadata edited.
fn lfm3_gguf(
    edit: impl FnOnce(&mut HashMap<String, GgufValue>),
) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let source = Path::new(FIXTURES).join("lfm3").join(GGUF);
    edited_gguf(&source, &dir.path().join(GGUF), |metadata, _| {
        edit(metadata);
        Ok(())
    })?;
    Ok(dir)
}

/// The tiny LFM3 GGUF as a d1 decision model with `calibration`, over a vocabulary with the tokens its answers need.
fn lfm3_d1_gguf(calibration: &[(&str, &[f32])]) -> anyhow::Result<tempfile::TempDir> {
    // ids the fixture's vocabulary leaves for these
    const TOKENS: [(usize, &str); 7] = [
        (3, "<|im_start|>"),
        (4, "<|im_end|>"),
        (266, "ye"),
        (D1_YES, "yes"),
        (D1_NO, "no"),
        (D1_COLON_BREAK, ":\u{10a}"),
        (270, "[PAD270]"),
    ];
    lfm3_gguf(|metadata| as_d1(metadata, calibration, &TOKENS))
}

/// Makes a tiny LFM3's metadata that of a d1 decision model, with `tokens` at their ids.
fn as_d1(
    metadata: &mut HashMap<String, GgufValue>,
    calibration: &[(&str, &[f32])],
    tokens: &[(usize, &str)],
) {
    // an ordinary token's type
    const NORMAL: GgufValue = GgufValue::I32(1);
    let template = "<|im_start|>user\n{% for image in images %}{{ image }}{% endfor %}\
                    {% if state is not none %}{{ state if state is string else state | tojson(indent=2) }}\n{% endif %}\
                    {{ instructions }}\
                    \n\nyes or no?<|im_end|>\n<|im_start|>assistant\n!";
    let text = |s: &str| GgufValue::String(s.into());
    metadata.insert("lfm3.attention.causal".into(), GgufValue::Bool(false));
    metadata.insert("lfm3.decision.type".into(), text("lfm3-d1"));
    metadata.insert("tokenizer.chat_template.systemone".into(), text(template));
    for (name, knots) in calibration {
        metadata.insert(
            format!("lfm3.decision.calibration.{name}"),
            GgufValue::Array(knots.iter().copied().map(GgufValue::F32).collect()),
        );
    }
    let mut set = |key: &str, edit: &dyn Fn(&mut Vec<GgufValue>)| {
        let Some(GgufValue::Array(values)) = metadata.get_mut(key) else {
            panic!("{key} is a list");
        };
        edit(values);
    };
    set("tokenizer.ggml.tokens", &|own| {
        for &(id, token) in tokens {
            own[id] = text(token);
        }
    });
    set("tokenizer.ggml.token_type", &|types| {
        for (id, _) in tokens
            .iter()
            .filter(|(_, token)| !token.starts_with(['<', '[']))
        {
            types[*id] = NORMAL;
        }
    });
    set("tokenizer.ggml.merges", &|merges| {
        *merges = ["y e", "ye s", "n o", ": \u{10a}"].map(text).into();
    });
}

/// A `multiple` choice asks about each option in one prompt, and its probability is read where the option's line of
/// the answer ends, also where the colon and the line break are one token.
async fn lfm3_d1_reads_each_option_of_a_multiple_choice() -> anyhow::Result<()> {
    const TOLERANCE: f64 = 1e-3;
    const OPTIONS: [&str; 3] = ["late", "torn", "wet"];
    const MAP: [f32; 4] = [0.0, 0.2, 1.0, 0.7];
    let gguf = lfm3_d1_gguf(&[("multiple", &MAP)])?;
    let request = json!({"state": "a box", "questions": {"marks": {
        "type": "choice", "multiple": true, "instructions": "which?",
        "criteria": {"late": "came late", "torn": null, "wet": ""},
    }}});
    let prompt = "<|im_start|>user\na box\nwhich?\n\nOptions:\n\"late\": came late\n\"torn\": torn\n\"wet\": wet\
                  \n\nReply with yes or no for each option.<|im_end|>\n<|im_start|>assistant\n!\
                  \"late\":\n\"torn\":\n\"wet\":";
    for device in devices() {
        for paged in [false, true] {
            let model = load_gguf(gguf.path(), device, paged).await?;
            let ids = token_ids(&model, prompt).await?;
            let logits = prompt_logits(&model, &ids).await?;
            let vocab = logits.len() / ids.len();
            let quote = ids[ids.len() - 2];
            let joined = ids
                .iter()
                .filter(|&&id| id as usize == D1_COLON_BREAK)
                .count();
            assert_eq!(joined, 3, "`:` and a line break are one token: {ids:?}");
            // the answer's lines are its last three closing quotes, each with its colon after it
            let mut ends: Vec<_> = (1..ids.len())
                .rev()
                .filter(|&i| {
                    ids[i - 1] == quote && (ids[i] as usize == D1_COLON_BREAK || i + 1 == ids.len())
                })
                .take(OPTIONS.len())
                .collect();
            ends.reverse();
            let want = ends.iter().map(|end| {
                let row = &logits[end * vocab..][..vocab];
                let holds = 1.0 / (1.0 + f64::from(row[D1_NO] - row[D1_YES]).exp());
                f64::from(MAP[1]) + holds * f64::from(MAP[3] - MAP[1])
            });
            let want: Vec<_> = want.collect();
            let response = model
                .decide(serde_json::from_value(request.clone())?)
                .await?;
            assert_eq!(response.usage.input_tokens as usize, ids.len());
            let DecisionAnswer::Choices {
                choices,
                probabilities,
            } = &response.answers["marks"]
            else {
                panic!("{:?}", response.answers["marks"]);
            };
            assert!(probabilities.keys().eq(OPTIONS), "{probabilities:?}");
            for (got, want) in probabilities.values().zip(&want) {
                assert!(
                    (got - want).abs() < TOLERANCE,
                    "{device:?} paged={paged}: {probabilities:?} vs {want:?}"
                );
            }
            let spread = want.iter().any(|p| (p - want[0]).abs() > 10.0 * TOLERANCE);
            assert!(spread, "the options' rows read alike: {want:?}");
            let held = probabilities.iter().filter(|(_, p)| **p >= 0.5);
            assert!(held.map(|(key, _)| key).eq(choices), "{choices:?}");
        }
    }
    Ok(())
}

async fn token_ids(model: &Model, text: &str) -> anyhow::Result<Vec<u32>> {
    let request = TokenizeRequest {
        model: None,
        text: text.into(),
        add_special_tokens: false,
    };
    Ok(model.tokenize(request).await?.tokens)
}

/// A `number` with a `range` is the median over its values' own tokens at the prompt's end, under its calibration.
async fn lfm3_d1_estimates_a_number_in_its_range() -> anyhow::Result<()> {
    // half of the answers are under the model's 0.8 quantile
    const MAP: [f32; 6] = [0.0, 0.0, 0.8, 0.5, 1.0, 1.0];
    const ASKED: [&str; 4] = ["how many?", "how late?", "how old?", "what?"];
    let gguf = lfm3_d1_gguf(&[("estimate", &MAP)])?;
    for device in devices() {
        for paged in [false, true] {
            let model = load_gguf(gguf.path(), device, paged).await?;
            let mut seen = Vec::new();
            for asked in ASKED {
                let prompt = format!(
                    "<|im_start|>user\na box\n{asked}\n\nEstimate from 0 to 9 days, in steps of 1. Reply with the number \
                     only.<|im_end|>\n<|im_start|>assistant\n!"
                );
                let ids = token_ids(&model, &prompt).await?;
                let logits = prompt_logits(&model, &ids).await?;
                let row = &logits[logits.len() / ids.len() * (ids.len() - 1)..];
                let mut mass = Vec::new();
                for value in 0..10 {
                    let token = token_ids(&model, &value.to_string()).await?;
                    mass.push(f64::from(row[token[0] as usize]).exp());
                }
                let total = mass.iter().sum::<f64>();
                // where the map takes 0.1, 0.5 and 0.9 from
                let want = [0.16, 0.8, 0.96].map(|share| {
                    let reached = |n: &usize| mass[..*n].iter().sum::<f64>() / total >= share;
                    ((1..=10).find(reached).unwrap() - 1) as f64
                });
                let response = model
                    .decide(serde_json::from_value(
                        json!({"state": "a box", "questions": {"n": {
                            "type": "number", "instructions": asked, "range": [0, 9], "step": 1, "unit": "days",
                        }}}),
                    )?)
                    .await?;
                assert_eq!(response.usage.input_tokens as usize, ids.len());
                let DecisionAnswer::Estimate {
                    number,
                    interval,
                    unit,
                } = &response.answers["n"]
                else {
                    panic!("{:?}", response.answers["n"]);
                };
                assert_eq!(
                    [interval[0], *number, interval[1]],
                    want,
                    "{device:?} paged={paged}: {asked} {mass:?}"
                );
                assert_eq!(unit.as_deref(), Some("days"));
                seen.push(want);
            }
            let varied = seen.iter().any(|want| *want != seen[0]);
            assert!(varied, "the questions read alike: {seen:?}");
        }
    }
    Ok(())
}

/// The options of a request change what is made of a question's probabilities, which stay as they are.
async fn lfm3_d1_reads_scores_and_choices_as_the_request_asks() -> anyhow::Result<()> {
    const ASKED: [&str; 5] = ["who?", "which?", "by what?", "a or b?", "from where?"];
    let gguf = lfm3_d1_gguf(&[])?;
    let Some(&device) = devices().first() else {
        return Ok(());
    };
    let model = load_gguf(gguf.path(), device, false).await?;
    let read = async |asked: &str, options: Value| {
        let mut request = json!({"state": "a box", "questions": {
            "level": {"type": "score", "instructions": "how late?", "criteria": ["a", "b", "c", "d"]},
            "carrier": {"type": "choice", "instructions": asked, "criteria": {
                "z": "I don't know", "x": null, "y": null,
            }},
        }});
        let options = options.as_object().cloned().unwrap_or_default();
        request.as_object_mut().unwrap().extend(options);
        let answers = model.decide(serde_json::from_value(request)?).await?;
        let DecisionAnswer::Score {
            score,
            probabilities: levels,
            ..
        } = &answers.answers["level"]
        else {
            panic!("{answers:?}");
        };
        let DecisionAnswer::Choice {
            choice,
            confidence,
            probabilities,
        } = &answers.answers["carrier"]
        else {
            panic!("{answers:?}");
        };
        assert_eq!(*confidence, probabilities[choice]);
        let levels = levels.values().copied().collect::<Vec<_>>();
        let known = probabilities["x"].max(probabilities["y"]);
        anyhow::Ok((
            *score,
            levels,
            choice.clone(),
            known / (1.0 - probabilities["z"]),
        ))
    };
    let (median, levels, ..) = read(ASKED[0], json!({})).await?;
    let mean = levels.iter().enumerate().map(|(i, p)| i as f64 * p);
    let mean = mean.sum::<f64>();
    let most = (0..levels.len()).max_by(|&a, &b| levels[a].total_cmp(&levels[b]));
    let half = |level: &usize| levels[..=*level].iter().sum::<f64>() >= 0.5;
    assert_eq!(Some(median), (0..levels.len()).find(half).map(|i| i as f64));
    let (got, same, ..) = read(ASKED[0], json!({"score_readout": "mean"})).await?;
    assert_eq!(same, levels);
    assert!(
        (got - mean).abs() < 1e-9 && (mean - median).abs() > 1e-3,
        "{got} {mean}"
    );
    let (got, ..) = read(ASKED[0], json!({"score_readout": "argmax"})).await?;
    assert_eq!(Some(got), most.map(|i| i as f64));

    let mut chosen = 0;
    for asked in ASKED {
        let (_, _, choice, share) = read(asked, json!({})).await?;
        if choice == "z" {
            continue;
        }
        chosen += 1;
        let (_, _, below, _) = read(asked, json!({"abstain_below": share + 0.01})).await?;
        let (_, _, above, _) = read(asked, json!({"abstain_below": share - 0.01})).await?;
        assert_eq!((below.as_str(), &above), ("z", &choice), "{asked}");
    }
    assert!(chosen > 0, "it never knows, which tests nothing");
    Ok(())
}

/// The questions of a set share one prompt, after one state: each is hidden from the others in full attention, which
/// no longer gives the answers of the same prompt read whole, nor those of each question alone.
async fn lfm3_d1_reads_a_set_of_questions_in_one_prompt() -> anyhow::Result<()> {
    const TOLERANCE: f64 = 2e-3;
    const TEMPLATE: &str = "tokenizer.chat_template.systemone";
    const ASK: &str = "\n\nyes or no?<|im_end|>\n<|im_start|>assistant\n!";
    let plain = lfm3_d1_gguf(&[])?;
    let gguf = tempfile::tempdir()?;
    edited_gguf(
        &plain.path().join(GGUF),
        &gguf.path().join(GGUF),
        |metadata, _| {
            let GgufValue::String(template) = &metadata[TEMPLATE] else {
                panic!("the template is text");
            };
            let template = template.replace("\n{% endif %}", "\nQUESTION:\n{% endif %}");
            metadata.insert(TEMPLATE.into(), GgufValue::String(template));
            Ok(())
        },
    )?;
    let questions = json!({
        "a": {"type": "noul", "instructions": "late?"},
        "b": {"type": "noul", "instructions": "is it torn?"},
        "c": {"type": "text", "instructions": "what?"},
        "d": {"type": "noul", "instructions": "wet?"},
    });
    let mut seen: Vec<Vec<f64>> = Vec::new();
    for device in devices() {
        for paged in [false, true] {
            let model = load_gguf(gguf.path(), device, paged).await?;
            let read = async |questions: &Value, size: Option<usize>| {
                let mut request = json!({"state": "a box", "questions": questions});
                if let Some(size) = size {
                    request["set_size"] = json!(size);
                }
                let response = model.decide(serde_json::from_value(request)?).await?;
                let values = response.answers.values().map(|answer| match answer {
                    DecisionAnswer::Noul { noul } => *noul,
                    DecisionAnswer::Text { found, .. } => *found,
                    other => panic!("{other:?}"),
                });
                anyhow::Ok((
                    values.collect::<Vec<_>>(),
                    response.usage.input_tokens as usize,
                ))
            };
            let far = |a: &[f64], b: &[f64]| {
                let apart = a.iter().zip(b).map(|(a, b)| (a - b).abs());
                apart.fold(0.0, f64::max)
            };
            let asked = format!("{device:?} paged={paged}");
            let (alone, alone_tokens) = read(&questions, None).await?;
            assert_eq!(read(&questions, Some(1)).await?.1, alone_tokens);
            let (set, set_tokens) = read(&questions, Some(4)).await?;
            assert!(set_tokens < alone_tokens, "{asked}");
            assert!(
                far(&alone, &set) > 5.0 * TOLERANCE,
                "{asked}: {alone:?} {set:?}"
            );

            // the second set starts over from the state
            let (pairs, _) = read(&questions, Some(2)).await?;
            let last = json!({"c": questions["c"], "d": questions["d"]});
            let (last, _) = read(&last, Some(2)).await?;
            assert!(
                far(&pairs[2..], &last) < TOLERANCE,
                "{asked}: {pairs:?} {last:?}"
            );

            let nouls = json!({"a": questions["a"], "b": questions["b"]});
            let (two, tokens) = read(&nouls, Some(2)).await?;
            let first = format!("<|im_start|>user\na box\nQUESTION:\nlate?{ASK}");
            let ids = token_ids(&model, &format!("{first}QUESTION:\nis it torn?{ASK}")).await?;
            assert_eq!(tokens, ids.len(), "{asked}");
            let logits = prompt_logits(&model, &ids).await?;
            let vocab = logits.len() / ids.len();
            let whole = [token_ids(&model, &first).await?.len(), ids.len()].map(|end| {
                let row = &logits[(end - 1) * vocab..][..vocab];
                1.0 / (1.0 + f64::from(row[D1_NO] - row[D1_YES]).exp())
            });
            assert!(
                far(&two, &whole) > 5.0 * TOLERANCE,
                "{asked}: {two:?} {whole:?}"
            );
            seen.push(set);
        }
    }
    for set in &seen {
        let same = set.iter().zip(&seen[0]);
        assert!(
            same.clone().all(|(a, b)| (a - b).abs() < 10.0 * TOLERANCE),
            "{seen:?}"
        );
    }
    Ok(())
}

/// A value read from the state runs between the tokens that the hidden rows of `start:` and `end:` score highest, and
/// the first row stands for no answer. The head writes the hidden states out, so the test scores the rows itself.
async fn lfm3_d1_reads_a_value_from_the_state() -> anyhow::Result<()> {
    const TOLERANCE: f64 = 1e-3;
    const MAP: [f32; 4] = [0.0, 0.1, 1.0, 0.9];
    const HEAD: &str = "<|im_start|>user\n";
    const EMBEDDINGS: &str = "token_embd.weight";
    const FOUND: [&str; 3] = ["found:text", "found:number", "found:date"];
    // each kind and the most tokens it runs over
    const KINDS: [(&str, usize); 3] = [("text", 512), ("number", 32), ("date", 32)];
    let tied = lfm3_d1_gguf(&FOUND.map(|name| (name, &MAP[..])))?;
    let gguf = tempfile::tempdir()?;
    edited_gguf(
        &tied.path().join(GGUF),
        &gguf.path().join(GGUF),
        |_, tensors| {
            let (vocab, width) = tensors[EMBEDDINGS].shape().dims2()?;
            let mut head = vec![0f32; vocab * width];
            (0..width).for_each(|i| head[i * width + i] = 1.0);
            let head = Tensor::from_vec(head, (vocab, width), &Device::Cpu)?;
            let head = QTensor::quantize(&head, GgmlDType::F32)?;
            tensors.insert("output.weight".into(), head);
            Ok(())
        },
    )?;
    let width = {
        let mut file = std::fs::File::open(gguf.path().join(GGUF))?;
        let content = gguf_file::Content::read(&mut file)?;
        content.tensor_infos["output.weight"].shape.dims2()?.1
    };
    let states = [
        json!("late by 12 days, paid 120 on 13/04/2026"),
        json!("a  b 7"),
        json!({"size": 4, "tag": "x\\y 5"}),
    ];
    for device in devices() {
        for paged in [false, true] {
            let model = load_gguf(gguf.path(), device, paged).await?;
            let mut lengths = Vec::new();
            for state in &states {
                let written = match state.as_str() {
                    Some(text) => text.to_string(),
                    None => serde_json::to_string_pretty(state)?,
                };
                let first = token_ids(&model, HEAD).await?.len();
                for (kind, most) in KINDS {
                    let prompt = format!(
                        "{HEAD}{written}\nwhere?\n\nRead the {kind} from the state, or nothing if it is absent.\
                         <|im_end|>\n<|im_start|>assistant\n!start:\nend:"
                    );
                    let ids = token_ids(&model, &prompt).await?;
                    let hidden = prompt_logits(&model, &ids).await?;
                    let vocab = hidden.len() / ids.len();
                    let row = |i: usize| &hidden[i * vocab..][..width];
                    // each character is a token of its own
                    let shown = written
                        .char_indices()
                        .filter(|(_, c)| *c != ' ' && *c != '\n');
                    let places = shown.map(|(at, _)| at).collect::<Vec<_>>();
                    let slot = |slot: usize| {
                        let score = |i: usize| {
                            let dot = row(slot).iter().zip(row(i)).map(|(a, b)| f64::from(a * b));
                            dot.sum::<f64>() / (width as f64).sqrt()
                        };
                        let rows = std::iter::once(0).chain(places.iter().map(|at| first + at));
                        let scores = rows.map(score).collect::<Vec<_>>();
                        let total = scores.iter().map(|z| z.exp()).sum::<f64>().ln();
                        scores.iter().map(|z| z - total).collect::<Vec<_>>()
                    };
                    let starts_at = ids.iter().rposition(|&id| id as usize == D1_COLON_BREAK);
                    let (starts, ends) = (slot(starts_at.unwrap()), slot(ids.len() - 1));
                    let want_found =
                        f64::from(MAP[1]) + (1.0 - starts[0].exp()) * f64::from(MAP[3] - MAP[1]);
                    let mut best = (f64::NEG_INFINITY, 0, 0);
                    for (s, start) in places.iter().enumerate() {
                        for (e, end) in places.iter().enumerate().skip(s) {
                            let score = starts[s + 1] + ends[e + 1];
                            if end - start < most && score > best.0 {
                                best = (score, *start, end + 1);
                            }
                        }
                    }
                    let response = model
                        .decide(serde_json::from_value(
                            json!({"state": state, "questions": {
                                "v": {"type": kind, "instructions": "where?"},
                            }}),
                        )?)
                        .await?;
                    assert_eq!(response.usage.input_tokens as usize, ids.len());
                    let (span, text, found) = match &response.answers["v"] {
                        DecisionAnswer::Text {
                            span, text, found, ..
                        }
                        | DecisionAnswer::Number {
                            span, text, found, ..
                        }
                        | DecisionAnswer::Date {
                            span, text, found, ..
                        } => (span, text, found),
                        other => panic!("{other:?}"),
                    };
                    let asked = format!("{device:?} paged={paged}: {kind} of {written:?}");
                    assert!(
                        (found - want_found).abs() < TOLERANCE,
                        "{asked}: {found} vs {want_found}"
                    );
                    assert!(
                        want_found >= 0.5,
                        "{asked}: nothing found, which tests no span"
                    );
                    let span = span.expect("a span");
                    if state.is_string() {
                        assert_eq!(span, [best.1, best.2], "{asked}");
                        assert_eq!(text.as_deref(), Some(&written[best.1..best.2]), "{asked}");
                    }
                    lengths.push(span[1] - span[0]);
                }
            }
            let varied = lengths.iter().any(|length| *length != lengths[0]);
            assert!(varied, "the answers all run alike: {lengths:?}");
        }
    }
    Ok(())
}

/// The tiny LFM3-VL as a d1 decision model whose tokenizer has the numbers to 999, and whose projector turns every patch
/// of a picture into the embedding of `patch`, if given, so a text of that token reads as the picture does.
fn lfm3_vl_d1(
    calibration: &[(&str, &[f32])],
    patch: Option<usize>,
) -> anyhow::Result<tempfile::TempDir> {
    const TOKENS: [(usize, &str); 4] = [
        (268, "ye"),
        (VL_YES, "yes"),
        (VL_NO, "no"),
        (VL_COLON_BREAK, ":\u{10a}"),
    ];
    // spreads the numbers' scores, so the edges are not all about the middle
    const NUMBER_STD: f32 = 0.5;
    const EMBEDDINGS: &str = "token_embd.weight";
    let source = Path::new(crate::small_vlm_tiny::FIXTURES).join("lfm3_vl");
    let dir = tempfile::tempdir()?;
    let text = |s: String| GgufValue::String(s);
    let mut picture = None;
    edited_gguf(
        &source.join(GGUF),
        &dir.path().join(GGUF),
        |metadata, tensors| {
            as_d1(metadata, calibration, &TOKENS);
            metadata.insert("lfm3.context_length".into(), GgufValue::U32(2048));
            let mut extend = |key: &str, more: Vec<GgufValue>| {
                let Some(GgufValue::Array(values)) = metadata.get_mut(key) else {
                    panic!("{key} is a list");
                };
                values.extend(more);
            };
            // 12 is in the fixture
            let numbers = || (10..1000u32).filter(|&n| n != 12);
            extend(
                "tokenizer.ggml.tokens",
                numbers().map(|n| text(n.to_string())).collect(),
            );
            let normal = numbers().map(|_| GgufValue::I32(1)).collect();
            extend("tokenizer.ggml.token_type", normal);
            let merges = (10..1000).flat_map(|n: u32| {
                let (head, tail) = (n / 10, n % 10);
                let first = n / 100;
                let two = (first > 0 && n / 10 % 10 > 0).then(|| format!("{first} {}", n % 100));
                [Some(format!("{head} {tail}")), two]
            });
            extend(
                "tokenizer.ggml.merges",
                merges.flatten().map(text).collect(),
            );
            let embeddings = tensors[EMBEDDINGS].dequantize(&Device::Cpu)?;
            let (_, width) = embeddings.dims2()?;
            picture = patch.map(|patch| embeddings.get(patch)).transpose()?;
            let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(7);
            let rows = crate::tiny_harness::rand_tensor(
                &mut rng,
                &[numbers().count(), width],
                NUMBER_STD,
            )?;
            let embeddings = Tensor::cat(&[&embeddings, &rows], 0)?;
            let embeddings = QTensor::quantize(&embeddings, GgmlDType::F32)?;
            tensors.insert(EMBEDDINGS.into(), embeddings);
            Ok(())
        },
    )?;
    let Some(picture) = picture else {
        std::fs::copy(source.join(MMPROJ), dir.path().join(MMPROJ))?;
        return Ok(dir);
    };
    edited_gguf(
        &source.join(MMPROJ),
        &dir.path().join(MMPROJ),
        |_, tensors| {
            let zeros = tensors["mm.2.weight"]
                .dequantize(&Device::Cpu)?
                .zeros_like()?;
            tensors.insert(
                "mm.2.weight".into(),
                QTensor::quantize(&zeros, GgmlDType::F32)?,
            );
            tensors.insert(
                "mm.2.bias".into(),
                QTensor::quantize(&picture, GgmlDType::F32)?,
            );
            Ok(())
        },
    )?;
    Ok(dir)
}

/// A `box` and `boxes` are read at the colons of their answer: yes or no, then a number for each edge.
async fn lfm3_d1_places_boxes_in_a_picture() -> anyhow::Result<()> {
    const EDGE_TOLERANCE: f64 = 0.02;
    const FOUND_TOLERANCE: f64 = 5e-3;
    const MAP: [f32; 4] = [0.0, 0.6, 1.0, 0.9];
    const PATCH: usize = 127;
    const PATCHES: usize = 64;
    const MOST: usize = 2;
    let ask_box = "Presence is yes or no.";
    let ask_boxes = "Every one of them, 16 at most, in reading order (left edge, then top). Present k is yes when there are \
                     at least k.";
    let scale = "Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, \
                 left and right from its left edge.";
    let reply_box =
        "Reply with yes or no at present, then one number at top, bottom, left and right.";
    let reply_boxes = "Reply with yes or no at each present, then its top, bottom, left and right.";
    let cases = [
        (
            json!({"type": "box", "instructions": "where?"}),
            ask_box,
            reply_box,
            "present:\ntop:\nbottom:\nleft:\nright:",
        ),
        // the last line break is one a third box would follow
        (
            json!({"type": "boxes", "instructions": "where?", "max": MOST}),
            ask_boxes,
            reply_boxes,
            "present 1:\ntop 1:\nbottom 1:\nleft 1:\nright 1:\npresent 2:\ntop 2:\nbottom 2:\nleft 2:\nright 2:\n",
        ),
    ];
    let dir = lfm3_vl_d1(&[("found:box", &MAP), ("found:boxes", &MAP)], Some(PATCH))?;
    let image = data_url((256, 256))?;
    for device in devices() {
        for paged in [false, true] {
            let model = load_gguf_pair(dir.path(), device, paged).await?;
            let case = format!("{device:?} paged={paged}");
            let patch = token_ids(&model, "x").await?;
            assert_eq!(patch, [PATCH as u32]);
            let mut numbers = Vec::new();
            for value in 0..1000 {
                let ids = token_ids(&model, &value.to_string()).await?;
                assert_eq!(ids.len(), 1, "{value} is one token");
                numbers.push(ids[0] as usize);
            }
            let colon = token_ids(&model, ":").await?[0];
            for (question, ask, reply, lines) in &cases {
                let picture = "x".repeat(PATCHES);
                let prompt = format!(
                    "<|im_start|>user\n<|vision_start|>{picture}<|vision_end|>a box\nwhere?\n\n{ask} {scale} {reply}\
                     <|im_end|>\n<|im_start|>assistant\n!{lines}"
                );
                let ids = token_ids(&model, &prompt).await?;
                let logits = prompt_logits(&model, &ids).await?;
                let vocab = logits.len() / ids.len();
                let slots = ids.iter().enumerate().rev();
                let slots =
                    slots.filter(|(_, id)| **id == colon || **id as usize == VL_COLON_BREAK);
                let mut slots: Vec<_> = slots.take(lines.matches(':').count()).collect();
                slots.reverse();
                let mut found = 1.0f64;
                let mut want = Vec::new();
                for block in slots.chunks(5) {
                    let row = |slot: usize| &logits[block[slot].0 * vocab..][..vocab];
                    let present = 1.0 / (1.0 + f64::from(row(0)[VL_NO] - row(0)[VL_YES]).exp());
                    found = found.min(f64::from(MAP[1]) + present * f64::from(MAP[3] - MAP[1]));
                    let median = |slot: usize| {
                        let mass: Vec<_> = numbers
                            .iter()
                            .map(|&n| f64::from(row(slot)[n]).exp())
                            .collect();
                        let half = mass.iter().sum::<f64>() / 2.0;
                        let mut sum = 0.0;
                        let reached = |p: &f64| {
                            sum += p;
                            sum >= half
                        };
                        mass.iter().position(reached).unwrap() as f64 / 1000.0
                    };
                    let side = |low: f64, high: f64| match low < high {
                        true => [low, high],
                        false => [(low + high - 0.001) / 2.0, (low + high + 0.001) / 2.0],
                    };
                    want.push((
                        found,
                        [side(median(1), median(2)), side(median(3), median(4))],
                    ));
                }
                want.sort_by(|(_, [a_top, a]), (_, [b_top, b])| {
                    (a[0], a_top[0]).partial_cmp(&(b[0], b_top[0])).unwrap()
                });
                let response = model
                    .decide(serde_json::from_value(json!({
                        "state": "a box", "files": [image], "questions": {"q": question},
                    }))?)
                    .await?;
                assert_eq!(response.usage.input_tokens as usize, ids.len(), "{case}");
                let got: Vec<_> = match &response.answers["q"] {
                    DecisionAnswer::Box { area, found, .. } => {
                        vec![(*found, area.expect("it is found"))]
                    }
                    DecisionAnswer::Boxes {
                        boxes,
                        count,
                        at_least,
                        presence,
                    } => {
                        assert_eq!((*count, *at_least, presence.len()), (MOST, true, MOST));
                        boxes.iter().map(|one| (one.found, one.area)).collect()
                    }
                    other => panic!("{other:?}"),
                };
                assert_eq!(got.len(), want.len());
                for ((found, area), (want_found, sides)) in got.iter().zip(&want) {
                    assert!(
                        (found - want_found).abs() < FOUND_TOLERANCE,
                        "{case}: {got:?} vs {want:?}"
                    );
                    let edges = [area.top, area.bottom, area.left, area.right];
                    for (edge, want) in edges.iter().zip(sides.as_flattened()) {
                        assert!(
                            (edge - want).abs() < EDGE_TOLERANCE,
                            "{case}: {got:?} vs {want:?}"
                        );
                    }
                }
                let edges = want.iter().flat_map(|(_, sides)| sides.as_flattened());
                let (low, high) = edges.fold((1.0f64, 0.0f64), |(low, high), &e| {
                    (low.min(e), high.max(e))
                });
                assert!(
                    high - low > 5.0 * EDGE_TOLERANCE,
                    "the edges read alike: {want:?}"
                );
            }
            let pictures =
                json!({"state": "a box", "files": [image, image], "questions": {"q": cases[0].0}});
            let error = model
                .decide(serde_json::from_value(pictures)?)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("exactly one picture"), "{error}");
        }
    }
    Ok(())
}

/// The d1 GGUF pair in `gguf` as LiquidAI lays the model out in safetensors, its template left to the engine.
fn d1_directory(
    gguf: &Path,
    calibration: &Value,
    most_pixels: usize,
) -> anyhow::Result<tempfile::TempDir> {
    const WEIGHTS: &str = "model.safetensors";
    let source = Path::new(crate::small_vlm_tiny::FIXTURES).join("lfm3_vl");
    let dir = tempfile::tempdir()?;
    let write =
        |name: &str, value: &Value| std::fs::write(dir.path().join(name), value.to_string());
    let read = |name: &str| -> anyhow::Result<Value> {
        Ok(serde_json::from_str(&std::fs::read_to_string(
            source.join(name),
        )?)?)
    };
    for name in ["tokenizer_config.json", "processor_config.json"] {
        std::fs::copy(source.join(name), dir.path().join(name))?;
    }
    let mut file = std::fs::File::open(gguf.join(GGUF))?;
    let content = gguf_file::Content::read(&mut file)?;
    let embeddings = content.tensor(&mut file, "token_embd.weight", &Device::Cpu)?;
    let embeddings = embeddings.dequantize(&Device::Cpu)?;
    let vocab = embeddings.dim(0)?;
    let mut tensors = inference_tensor::safetensors::load(source.join(WEIGHTS), &Device::Cpu)?;
    tensors.insert(
        "model.language_model.embed_tokens.weight".into(),
        embeddings,
    );
    inference_tensor::safetensors::save(&tensors, dir.path().join(WEIGHTS))?;

    // splits texts as the GGUF's does, which the fixture's own does not
    let metadata = content.metadata.clone().into_iter().collect();
    inference_gguf::convert_gguf_metadata_to_hf_tokenizer(&metadata)?
        .tokenizer
        .save(dir.path().join("tokenizer.json"), false)
        .map_err(anyhow::Error::msg)?;

    let mut config = read("config.json")?;
    for (key, value) in [
        ("architectures", json!(["D1Model"])),
        ("d1_codes", json!(2)),
        ("d1_attention", json!("set")),
        ("d1_numbers", json!(true)),
        ("d1_set_size", json!(16)),
        ("d1_vision_max_pixels", json!(most_pixels)),
    ] {
        config[key] = value;
    }
    config["text_config"]["vocab_size"] = json!(vocab);
    config["text_config"]["max_position_embeddings"] = json!(2048);
    write("config.json", &config)?;
    write("calibration.json", calibration)?;
    Ok(dir)
}

/// A d1's safetensors directory, and the UQFF written from it, answer every type of question as its GGUF pair does.
async fn lfm3_d1_answers_from_safetensors_as_from_its_gguf() -> anyhow::Result<()> {
    const TOLERANCE: f64 = 1e-4;
    const TEMPERATURE: f64 = 1.3;
    const TABLES: [&str; 9] = [
        "found:text",
        "found:number",
        "found:date",
        "found:box",
        "found:boxes",
        "box",
        "boxes",
        "estimate",
        "multiple",
    ];
    // the widest square of cells under it is 9 on a side
    const MOST_PIXELS: usize = 90_000;
    const CELL: u32 = 32;
    // one table each, so a table read for another shows
    let knots = |i: usize| [[0.0, 0.01 * (i + 1) as f64], [1.0, 0.95 - 0.01 * i as f64]];
    let tables: serde_json::Map<_, _> = TABLES
        .iter()
        .enumerate()
        .map(|(i, name)| (name.to_string(), json!(knots(i))))
        .collect();
    let calibration = json!({"default": TEMPERATURE, "temperatures": {}, "tables": tables});
    let flat: Vec<(&str, Vec<f32>)> = TABLES
        .iter()
        .enumerate()
        .map(|(i, name)| {
            (
                *name,
                knots(i).as_flattened().iter().map(|&x| x as f32).collect(),
            )
        })
        .collect();
    let flat: Vec<_> = flat
        .iter()
        .map(|(name, knots)| (*name, &knots[..]))
        .collect();
    let tied = lfm3_vl_d1(&flat, None)?;
    let gguf = tempfile::tempdir()?;
    edited_gguf(
        &tied.path().join(GGUF),
        &gguf.path().join(GGUF),
        |metadata, _| {
            let template = inference_nn::decision::D1_LFM3_TEMPLATE.to_string();
            metadata.insert(
                "tokenizer.chat_template.systemone".into(),
                GgufValue::String(template),
            );
            for kind in ["noul", "choice", "score"] {
                metadata.insert(
                    format!("lfm3.decision.temperature.{kind}"),
                    GgufValue::F32(TEMPERATURE as f32),
                );
            }
            Ok(())
        },
    )?;
    edited_gguf(
        &tied.path().join(MMPROJ),
        &gguf.path().join(MMPROJ),
        |metadata, _| {
            let most = GgufValue::U32(MOST_PIXELS as u32);
            metadata.insert("clip.vision.image_input_max_pixels".into(), most);
            Ok(())
        },
    )?;
    let directory = d1_directory(gguf.path(), &calibration, MOST_PIXELS)?;

    let (small, large) = (
        data_url((8 * CELL, 8 * CELL))?,
        data_url((16 * CELL, 16 * CELL))?,
    );
    let boxes = json!({"where": {"type": "box", "instructions": "where?"}});
    let requests = [
        json!({"state": {"note": "12 jars, 2024-05-06"}, "questions": {
            "yes": {"type": "noul", "instructions": "ok?", "criteria": {"true": "fine", "false": "bad"}},
            "bare": {"type": "noul", "instructions": "ok?"},
            "which": {"type": "choice", "instructions": "which?", "criteria": {"late_one": null, "torn": "ripped"}},
            "marks": {"type": "choice", "multiple": true, "instructions": "which?", "criteria": {"late": "x", "wet": null}},
            "grade": {"type": "score", "instructions": "how good?", "criteria": ["bad", "fair", "good"]},
            "much": {"type": "number", "instructions": "how many?", "range": [0, 50]},
        }}),
        json!({"state": "12 jars, 2024-05-06", "questions": {
            "name": {"type": "text", "instructions": "what?"},
            "count": {"type": "number", "instructions": "how many?"},
            "day": {"type": "date", "instructions": "when?"},
        }}),
        json!({"state": "a box", "files": [small], "questions": boxes}),
        json!({"state": "a box", "files": [large], "questions": boxes}),
        json!({"state": "a box", "files": [large], "questions": {
            "all": {"type": "boxes", "instructions": "where?", "max": 2},
            "ok": {"type": "noul", "instructions": "ok?"},
        }}),
    ];
    let ask = async |model: &Model| -> anyhow::Result<Vec<Value>> {
        let mut answers = Vec::new();
        for request in &requests {
            let response = model
                .decide(serde_json::from_value(request.clone())?)
                .await?;
            answers.push(json!([response.usage.input_tokens, response.answers]));
        }
        Ok(answers)
    };
    let want = ask(&load_gguf_pair(gguf.path(), None, false).await?).await?;
    let tokens = |answer: &Value| answer[0].as_u64().unwrap();
    assert_eq!(tokens(&want[3]) - tokens(&want[2]), 9 * 9 - 8 * 8);

    let load = async |builder: MultimodalModelBuilder| -> anyhow::Result<Model> {
        load!(builder, None::<&str>, false, None::<usize>)
    };
    let checkpoint = || MultimodalModelBuilder::new(directory.path().to_string_lossy());
    assert_close(&ask(&load(checkpoint()).await?).await?, &want, TOLERANCE);

    let written = tempfile::tempdir()?;
    let builder = checkpoint()
        .with_isq(IsqType::Q8_0)
        .write_uqff(written.path().join(UQFF_FILE));
    let want = ask(&load(builder).await?).await?;
    let files = traces::uqff_files(written.path())?;
    let builder = MultimodalModelBuilder::new(written.path().to_string_lossy())
        .from_uqff(files[..1].to_vec());
    assert_close(&ask(&load(builder).await?).await?, &want, TOLERANCE);
    Ok(())
}

/// Two answers alike but for `tolerance` between their numbers.
fn assert_close(got: &[Value], want: &[Value], tolerance: f64) {
    fn close(got: &Value, want: &Value, tolerance: f64) -> bool {
        match (got, want) {
            (Value::Number(got), Value::Number(want)) => {
                (got.as_f64().unwrap() - want.as_f64().unwrap()).abs() <= tolerance
            }
            (Value::Array(got), Value::Array(want)) => {
                got.len() == want.len()
                    && got
                        .iter()
                        .zip(want)
                        .all(|(got, want)| close(got, want, tolerance))
            }
            (Value::Object(got), Value::Object(want)) => {
                got.keys().eq(want.keys())
                    && got
                        .values()
                        .zip(want.values())
                        .all(|(got, want)| close(got, want, tolerance))
            }
            _ => got == want,
        }
    }
    assert_eq!(got.len(), want.len());
    for (got, want) in got.iter().zip(want) {
        assert!(close(got, want, tolerance), "{got:#}\nfor\n{want:#}");
    }
}

fn data_url((width, height): (u32, u32)) -> anyhow::Result<String> {
    use base64::Engine as _;
    let mut png = std::io::Cursor::new(Vec::new());
    crate::small_vlm_tiny::picture((width, height)).write_to(&mut png, image::ImageFormat::Png)?;
    let encoded = base64::engine::general_purpose::STANDARD.encode(png.into_inner());
    Ok(format!("data:image/png;base64,{encoded}"))
}

/// The d1 decision models' reading: every row of the full attention sees the whole prompt, from either format, and a
/// causal reading is far off (scripts/lfm3_d1_tiny_reference.py).
async fn lfm3_reads_a_prompt_both_ways() -> anyhow::Result<()> {
    const CPU_TOL: f32 = 1e-4;
    const CUDA_TOL: f32 = 5e-3;
    const VISIBLE: f32 = 0.5;
    let prompt = golden("lfm3")?.prompt;
    let expected = std::fs::read_to_string(format!("{FIXTURES}/lfm3/both_ways.json"))?;
    let expected: BothWays = serde_json::from_str(&expected)?;
    let gguf = lfm3_gguf(|metadata| {
        metadata.insert("lfm3.attention.causal".into(), GgufValue::Bool(false));
    })?;
    let off = async |model: Model| -> anyhow::Result<f32> {
        let logits = prompt_logits(&model, &prompt).await?;
        let vocab = expected.logits[0].len();
        let rows = expected.rows.iter().zip(&expected.logits);
        Ok(rows
            .map(|(row, expected)| max_abs_diff(&logits[row * vocab..][..vocab], expected))
            .fold(0.0, f32::max))
    };
    let two_way = checkpoint("lfm3", Some(&json!({"is_causal": false})))?;
    let causal = checkpoint("lfm3", None)?;
    for device in devices() {
        let tol = if device.is_some() { CUDA_TOL } else { CPU_TOL };
        for paged in [false, true] {
            for (format, model) in [
                (
                    "safetensors",
                    load_safetensors(two_way.path(), device, paged).await?,
                ),
                ("gguf", load_gguf(gguf.path(), device, paged).await?),
            ] {
                let off = off(model).await?;
                eprintln!("{format} {device:?} paged={paged}: {off}");
                assert!(off < tol, "{format} {device:?} paged={paged}: {off}");
            }
        }
        let off = off(load_safetensors(causal.path(), device, true).await?).await?;
        assert!(off > VISIBLE, "a causal reading is off by {off}");
    }
    Ok(())
}

async fn lfm3_no_sandwich() -> anyhow::Result<()> {
    check_published(Published {
        name: "lfm3_no_sandwich",
        paged: true,
        gguf_alone: true,
        wrong: vec![json!({"sliding_window": 9})],
    })
    .await
}

published_concurrent_cases!([
    lfm3: 768,
    lfm3_d1_reads_each_option_of_a_multiple_choice: 768,
    lfm3_d1_estimates_a_number_in_its_range: 768,
    lfm3_d1_reads_scores_and_choices_as_the_request_asks: 768,
    lfm3_d1_reads_a_set_of_questions_in_one_prompt: 768,
    lfm3_d1_reads_a_value_from_the_state: 768,
    lfm3_d1_places_boxes_in_a_picture: 768,
    lfm3_d1_answers_from_safetensors_as_from_its_gguf: 768,
    lfm3_reads_a_prompt_both_ways: 768,
    lfm3_no_sandwich: 768,
]);
