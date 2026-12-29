'use strict';

/**
 * Behavior tests for auto-capture pattern detection.
 *
 * Run: node --test claude-hooks/tests/auto-capture-patterns.test.js
 *
 * Regression guard for the "error" false-positive bug: cautionary messages
 * that merely contain an error trigger word as a SUBSTRING of a larger word
 * (e.g. "unresolved" contains "resolved") must not be classified as errors.
 */

const { test } = require('node:test');
const assert = require('node:assert');
const { detectPatterns } = require('../utilities/auto-capture-patterns');

// detectPatterns requires content >= 300 chars; pad with neutral filler that
// contains no other pattern trigger words.
const FILLER = ' The situation was written down carefully and the next steps are'
    + ' clearly outlined. We wait for a reply before we continue. Everything'
    + ' else stays as it was for now and gets looked at again later once there'
    + ' is enough time available for that today and tomorrow morning as well.';

test('substring of an error word inside a larger word is not classified as error', () => {
    // "unresolved" contains "resolved" only as a substring.
    const content = 'We looked at the merge state and the state is still unresolved.' + FILLER;
    const result = detectPatterns(content);
    assert.notStrictEqual(result.matchedPattern, 'error',
        `expected not "error", got "${result.matchedPattern}"`);
});

test('a genuine failure message is still classified as error', () => {
    const content = 'While updating the branch the git pull failed because an open merge was in the way.' + FILLER;
    const result = detectPatterns(content);
    assert.strictEqual(result.matchedPattern, 'error',
        `expected "error", got "${result.matchedPattern}"`);
});

// --- Chinese capture (#2391) ---
// Chinese reports run ~230-250 chars where English needs 400+; CJK chars
// count double toward the 300-char floor, and each lexicon has a Chinese
// branch (no \b: Chinese has no word boundaries).
const ZH_FILLER = '这件事的来龙去脉已经写清楚了，后面的安排也都列了出来，'
    + '等对方回复之后再继续推进，其余部分先保持原样，过几天再回头看一遍，'
    + '确认没有遗漏的地方再做下一步处理，今天先到这里，明天上午接着弄。';

test('a Chinese decision report is captured as decision', () => {
    const content = '讨论完了，就这么定了：以后都走多把钥匙隔离的路子，共享分区加各自的私有分区，旧的主钥匙先保留不动。' + ZH_FILLER + ZH_FILLER;
    const result = detectPatterns(content);
    assert.strictEqual(result.matchedPattern, 'decision',
        `expected "decision", got "${result.matchedPattern}" (${result.reason || ''})`);
});

test('a Chinese error/fix report is captured as error', () => {
    const content = '昨晚的故障查清了，根源是代理的密码写死在脚本里，轮换之后鉴权一直报错，现在已修复并验证恢复。' + ZH_FILLER + ZH_FILLER;
    const result = detectPatterns(content);
    assert.strictEqual(result.matchedPattern, 'error',
        `expected "error", got "${result.matchedPattern}" (${result.reason || ''})`);
});

test('a short Chinese ruling clears the floor via CJK weighting', () => {
    // ~170 chars raw, ~320 effective: below the old raw 300 floor.
    const content = '定了，备份每天凌晨跑，保留七天，恢复演练下周做一次，'
        + '其余的先不动，等窗口期到了再统一处理，这条记下来以后照此执行，'
        + '不要再临时改时间了，改之前先在群里说一声，大家确认完再动手，'
        + '免得又出现两边对不上的情况，这次的教训就是沟通太晚，提前说清楚'
        + '能省很多事，后面所有类似的安排都按这个规矩来，谁有不同意见提前提出来，过后就不再翻旧账了。';
    assert.ok(content.length < 300, `sample should be under raw floor, is ${content.length}`);
    const result = detectPatterns(content);
    assert.strictEqual(result.matchedPattern, 'decision',
        `expected "decision", got "${result.matchedPattern}" (${result.reason || ''})`);
});

test('plain Chinese chat is not captured', () => {
    const content = '今天天气不错，中午一起去吃面吧，那家新开的店排队的人挺多，'
        + '我们早点过去占个位置，吃完顺路去买点水果，晚上回来把阳台的花浇一下，'
        + '顺便看看快递到了没有，上次买的那个东西应该快送到了，到了记得拆开检查，'
        + '没问题就放柜子里，周末有空再慢慢整理，这几天先这样安排着。';
    const result = detectPatterns(content);
    assert.strictEqual(result.isValuable, false,
        `expected no capture, got "${result.matchedPattern}"`);
});

test('English length behavior is unchanged', () => {
    const { effectiveLength } = require('../utilities/auto-capture-patterns');
    assert.strictEqual(effectiveLength('hello world'), 11);
    assert.strictEqual(effectiveLength('你好世界'), 8);
    const short = 'We decided to go with the new plan and that is final.';
    assert.strictEqual(detectPatterns(short).isValuable, false);
});

// Maintainer review on #2391: with CJK double-counting the floor drops to
// ~150 Chinese chars, so everyday phrases wrapped in ~190 chars of neutral
// text must not be captured. These four were all captured before the
// lexicon was tightened.
for (const phrase of ['不要再问我了', '你来决定吧', '这个还没决定', '测试没有失败']) {
    test(`neutral Chinese text containing "${phrase}" is not captured`, () => {
        const content = phrase + '。' + ZH_FILLER + ZH_FILLER;
        const result = detectPatterns(content);
        assert.strictEqual(result.isValuable, false,
            `expected no capture, got "${result.matchedPattern}"`);
    });
}

// Bare 定了 also ends ordinary words: 稳定了 (became stable), 规定了 (stipulated).
for (const phrase of ['网络已经稳定了', '参数设定了', '文档里规定了格式', '你一定了解这个', '端口已经绑定了', '原因确定了']) {
    test(`a status update containing "${phrase}" is not a decision`, () => {
        const result = detectPatterns(phrase + '。' + ZH_FILLER + ZH_FILLER);
        assert.strictEqual(result.isValuable, false,
            `expected no capture, got "${result.matchedPattern}"`);
    });
}

test('a fix report ending in 稳定了 is captured as error, not decision', () => {
    const result = detectPatterns('已修复，现在服务稳定了。' + ZH_FILLER + ZH_FILLER);
    assert.strictEqual(result.matchedPattern, 'error');
});

for (const phrase of ['定了，备份每天凌晨跑', '就这么定了', '我们决定了', '方案定了', '时间定了', '敲定了发布日期']) {
    test(`the stated decision "${phrase}" is still captured as decision`, () => {
        const result = detectPatterns(phrase + '。' + ZH_FILLER + ZH_FILLER);
        assert.strictEqual(result.matchedPattern, 'decision');
    });
}

test('a stated Chinese decision with 决定 is still captured as decision', () => {
    const content = '我们决定采用多把钥匙隔离的路子，共享分区加各自的私有分区，旧的主钥匙先保留不动。' + ZH_FILLER + ZH_FILLER;
    const result = detectPatterns(content);
    assert.strictEqual(result.matchedPattern, 'decision',
        `expected "decision", got "${result.matchedPattern}" (${result.reason || ''})`);
});

// The dsh hooks carry a second copy of the lexicon
// (dsh/memory-hooks/patterns.js); the two must not drift apart.
test('dsh patterns copy matches the claude-hooks lexicon', async () => {
    const { PATTERNS, effectiveLength } = require('../utilities/auto-capture-patterns');
    const dsh = await import('../../dsh/memory-hooks/patterns.js');
    assert.deepStrictEqual(Object.keys(dsh.PATTERNS).sort(), Object.keys(PATTERNS).sort());
    for (const [name, pattern] of Object.entries(PATTERNS)) {
        assert.strictEqual(dsh.PATTERNS[name].regex.source, pattern.regex.source,
            `regex drift in "${name}"`);
        assert.strictEqual(dsh.PATTERNS[name].priority, pattern.priority,
            `priority drift in "${name}"`);
    }
    assert.strictEqual(dsh.effectiveLength('你好世界 hello'), effectiveLength('你好世界 hello'));
    const samples = [
        '讨论完了，就这么定了：以后都走多把钥匙隔离的路子。' + ZH_FILLER + ZH_FILLER,
        '不要再问我了。' + ZH_FILLER + ZH_FILLER,
        '你来决定吧。' + ZH_FILLER + ZH_FILLER,
    ];
    for (const sample of samples) {
        assert.strictEqual(dsh.detectPatterns(sample).matchedPattern,
            detectPatterns(sample).matchedPattern);
        assert.strictEqual(dsh.detectPatterns(sample).isValuable,
            detectPatterns(sample).isValuable);
    }
});

for (const [phrase, expected] of [
    ['原来是缓存没有刷新', 'learning'],
    ['新版本已部署到服务器', 'implementation'],
    ['改之前务必先备份', 'important'],
]) {
    test(`"${phrase}" is captured as ${expected}`, () => {
        const result = detectPatterns(phrase + '，' + ZH_FILLER + ZH_FILLER);
        assert.strictEqual(result.matchedPattern, expected, result.reason);
    });
}

test('Chinese code discussion is captured from 600 effective characters', () => {
    // Two characters of 接口, then neutral characters that count double.
    const atFloor = '接口' + '看'.repeat(298);
    const below = '接口' + '看'.repeat(297) + '.';
    assert.strictEqual(detectPatterns(atFloor).matchedPattern, 'code');
    assert.strictEqual(detectPatterns(below).isValuable, false);
});
