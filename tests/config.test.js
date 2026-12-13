import test from 'node:test';
import assert from 'node:assert/strict';
import {
    requireEnv,
    getSharedIndexName,
    getScoreThreshold,
    getPineconeCloud,
    getPineconeRegion,
    assertIndexCompatible,
    isNotFoundError,
    createChatModel,
    createExtractionModel,
    DEFAULT_SCORE_THRESHOLD,
    EMBEDDING_DIMENSION,
    INDEX_METRIC,
    CHAT_MODEL,
} from '../src/config.js';

const MANAGED_ENV = [
    'OPENROUTER_API_KEY',
    'PINECONE_API_KEY',
    'PINECONE_INDEX_NAME',
    'SCORE_THRESHOLD',
    'PINECONE_CLOUD',
    'PINECONE_REGION',
    'EXTRACTION_REASONING',
];

function withEnv(overrides, fn) {
    const saved = {};
    for (const name of MANAGED_ENV) {
        saved[name] = process.env[name];
        if (Object.hasOwn(overrides, name)) {
            if (overrides[name] === undefined) delete process.env[name];
            else process.env[name] = overrides[name];
        } else {
            delete process.env[name];
        }
    }

    try {
        return fn();
    } finally {
        for (const name of MANAGED_ENV) {
            if (saved[name] === undefined) delete process.env[name];
            else process.env[name] = saved[name];
        }
    }
}

test('models are declared in one place', () => {
    const expectedChatModel = process.env.CHAT_MODEL || process.env.OPENROUTER_CHAT_MODEL || 'inclusionai/ling-3.0-flash';
    assert.equal(CHAT_MODEL, expectedChatModel);
    assert.equal(EMBEDDING_DIMENSION, Number(process.env.EMBEDDING_DIMENSION) || 1024);
    assert.equal(INDEX_METRIC, 'cosine');
});

test('the chat model uses the configured model', () => {
    withEnv({ OPENROUTER_API_KEY: 'dummy-key' }, () => {
        const answerModel = createChatModel();
        assert.equal(answerModel.model, CHAT_MODEL);
        assert.equal(answerModel.temperature, 0.3);
    });
});

test('requireEnv rejects missing, blank, and whitespace-only values', () => {
    withEnv({ OPENROUTER_API_KEY: undefined }, () => {
        assert.throws(() => requireEnv('OPENROUTER_API_KEY'), /OPENROUTER_API_KEY is not set in \.env/);
    });
    withEnv({ OPENROUTER_API_KEY: '' }, () => {
        assert.throws(() => requireEnv('OPENROUTER_API_KEY'), /OPENROUTER_API_KEY is not set in \.env/);
    });
    withEnv({ OPENROUTER_API_KEY: '   ' }, () => {
        assert.throws(() => requireEnv('OPENROUTER_API_KEY'), /OPENROUTER_API_KEY is not set in \.env/);
    });
});

test('requireEnv trims a valid value', () => {
    withEnv({ OPENROUTER_API_KEY: '  secret-key  ' }, () => {
        assert.equal(requireEnv('OPENROUTER_API_KEY'), 'secret-key');
    });
});

test('getSharedIndexName defaults and accepts Pinecone-compatible names', () => {
    withEnv({ PINECONE_INDEX_NAME: undefined }, () => assert.equal(getSharedIndexName(), 'rag-shared'));
    withEnv({ PINECONE_INDEX_NAME: '   ' }, () => assert.equal(getSharedIndexName(), 'rag-shared'));
    for (const name of ['a', 'rag-shared', 'index-123', '123']) {
        withEnv({ PINECONE_INDEX_NAME: name }, () => assert.equal(getSharedIndexName(), name));
    }
});

test('getSharedIndexName rejects invalid names', () => {
    for (const name of ['My_Index', '-leading', 'trailing-', 'UPPER', 'has space', 'a'.repeat(46)]) {
        withEnv({ PINECONE_INDEX_NAME: name }, () => assert.throws(() => getSharedIndexName(), /PINECONE_INDEX_NAME/));
    }
});

test('getScoreThreshold uses the default for blank values', () => {
    withEnv({ SCORE_THRESHOLD: undefined }, () => {
        assert.equal(getScoreThreshold(), DEFAULT_SCORE_THRESHOLD);
    });
    withEnv({ SCORE_THRESHOLD: '' }, () => {
        assert.equal(getScoreThreshold(), DEFAULT_SCORE_THRESHOLD);
    });
    withEnv({ SCORE_THRESHOLD: '   ' }, () => {
        assert.equal(getScoreThreshold(), DEFAULT_SCORE_THRESHOLD);
    });
});

test('getScoreThreshold parses valid numbers and rejects garbage', () => {
    for (const [raw, expected] of [['0.75', 0.75], ['-1', -1], ['1', 1], [' 0.5 ', 0.5]]) {
        withEnv({ SCORE_THRESHOLD: raw }, () => {
            assert.equal(getScoreThreshold(), expected);
        });
    }

    for (const raw of ['0.6abc', 'abc', '2', '-1.5', 'NaN']) {
        withEnv({ SCORE_THRESHOLD: raw }, () => {
            assert.throws(() => getScoreThreshold(), /SCORE_THRESHOLD must be a number between -1 and 1/);
        });
    }
});

test('Pinecone cloud and region fall back to defaults for blank values', () => {
    withEnv({ PINECONE_CLOUD: '', PINECONE_REGION: '   ' }, () => {
        assert.equal(getPineconeCloud(), 'aws');
        assert.equal(getPineconeRegion(), 'us-east-1');
    });
});

test('Pinecone cloud and region are trimmed when set', () => {
    withEnv({ PINECONE_CLOUD: ' gcp ', PINECONE_REGION: ' europe-west4 ' }, () => {
        assert.equal(getPineconeCloud(), 'gcp');
        assert.equal(getPineconeRegion(), 'europe-west4');
    });
});

test('assertIndexCompatible accepts a matching index', () => {
    assert.doesNotThrow(() =>
        assertIndexCompatible({ dimension: EMBEDDING_DIMENSION, metric: INDEX_METRIC }, 'node-pdf-rag')
    );
});

test('assertIndexCompatible rejects a dimension mismatch', () => {
    assert.throws(
        () => assertIndexCompatible({ dimension: 768, metric: INDEX_METRIC }, 'node-pdf-rag'),
        /dimension 768/
    );
});

test('assertIndexCompatible rejects a metric mismatch', () => {
    assert.throws(
        () => assertIndexCompatible({ dimension: EMBEDDING_DIMENSION, metric: 'dotproduct' }, 'node-pdf-rag'),
        /metric "dotproduct"/
    );
});

test('isNotFoundError recognizes Pinecone not-found errors', () => {
    assert.equal(isNotFoundError(Object.assign(new Error('missing'), { name: 'PineconeNotFoundError' })), true);
    assert.equal(isNotFoundError(new Error('404 Not Found')), true);
    assert.equal(isNotFoundError(new Error('401 Unauthorized')), false);
    assert.equal(isNotFoundError('plain string'), false);
});

test('the extraction model reasons unless EXTRACTION_REASONING=false', () => {
    withEnv({ OPENROUTER_API_KEY: 'dummy-key', EXTRACTION_REASONING: undefined }, () => {
        assert.equal(createExtractionModel().modelKwargs.reasoning, undefined);
    });
    withEnv({ OPENROUTER_API_KEY: 'dummy-key', EXTRACTION_REASONING: 'false' }, () => {
        assert.deepEqual(createExtractionModel().modelKwargs.reasoning, { enabled: false });
    });
});
