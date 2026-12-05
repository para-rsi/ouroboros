import { request } from 'node:http';

function post(name, parameters, signal) {
    const body = JSON.stringify(parameters);
    return new Promise((resolve, reject) => {
        const req = request({
            socketPath: '/host-tools.sock',
            path: `/tools/${name}`,
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Content-Length': Buffer.byteLength(body),
            },
            signal,
        }, response => {
            let text = '';
            response.setEncoding('utf8');
            response.on('data', chunk => { text += chunk; });
            response.on('error', reject);
            response.on('end', () => {
                try {
                    const result = JSON.parse(text);
                    if (response.statusCode !== 200) {
                        throw new Error(result.error ?? `Host tools HTTP ${response.statusCode}`);
                    }
                    resolve({ content: [{ type: 'text', text }], details: result });
                } catch (error) {
                    reject(error);
                }
            });
        });
        req.on('error', reject);
        req.end(body);
    });
}

const string = description => ({ type: 'string', description });

export default function registerHostTools(pi) {
    pi.registerTool({
        name: 'budget_status',
        label: 'Research budget',
        description: 'Get remaining research time, the best development score after the queue probe, and live GPU contention and free cards.',
        parameters: { type: 'object', properties: {}, additionalProperties: false },
        execute: (_id, parameters, signal) => post('budget_status', parameters, signal),
    });
    pi.registerTool({
        name: 'request_gpu_switch',
        label: 'Switch GPU',
        description: 'Reserve an idle GPU. Save cross-machine checkpoints in /work, then finish the response to continue the same session.',
        parameters: {
            type: 'object',
            properties: { reason: string('Describe GPU contention or an out-of-memory failure') },
            required: ['reason'],
            additionalProperties: false,
        },
        execute: (_id, parameters, signal) => post('request_gpu_switch', parameters, signal),
    });
    pi.registerTool({
        name: 'evaluate_candidate',
        label: 'Evaluate candidate',
        description: 'Freeze a workspace artifact, score it on trusted development data, and run the sealed queue prefix probe.',
        parameters: {
            type: 'object',
            properties: {
                artifact: string('Path relative to /work'),
                entry: string('Entry path relative to the artifact, normally replay.py'),
                hypothesis: string('What this experiment tests'),
                competing_explanation: string('Rival explanation for the effect'),
                revisit_when: string('Evidence or conditions that justify revisiting the result'),
                error_id: string('Optional error ID from the development brief'),
                workspace_base: string('Optional candidate ID used as a starting point when forking'),
            },
            required: ['artifact', 'entry'],
            additionalProperties: false,
        },
        execute: (_id, parameters, signal) => post('evaluate_candidate', parameters, signal),
    });

    const enabled = new Set((process.env.GEN2_ONLINE_TOOLS ?? '').split(','));
    const strings = description => ({ type: 'array', items: string(description), maxItems: 32 });
    const operations = [
        ['install_packages', 'Install packages', 'Add binary packages to a new read-only Python environment. The Host restarts the same session with the new environment.',
            { packages: { ...strings('Package name or exact version pin'), minItems: 1 } }, ['packages']],
        ['search_assets', 'Search cluster assets', 'Search the Host catalog for assets and their availability in this sandbox.',
            { query: string('Search terms'), modality: string('Data modality'), kind: { enum: ['model', 'dataset'], type: 'string' },
                host: string('Machine filter'), limit: { type: 'integer', minimum: 1, maximum: 100 } }, []],
        ['request_help', 'Request Host help', 'Ask the operator for help and pause until the request is cleared.',
            { reason: string('What is blocking work'), unblock_steps: string('What would unblock work'),
                line_id: string('Associated research line'), evidence_refs: strings('Evidence reference') }, ['reason']],
        ['submit_candidate', 'Submit candidate', 'Request public leaderboard feedback or submit a sealed seat through approved Host credentials and quota.',
            { candidate_id: string('Verified candidate ID'), submission_kind: { type: 'string', enum: ['mid', 'final'] } },
            ['candidate_id', 'submission_kind']],
    ];
    for (const [name, label, description, properties, required] of operations) {
        if (!enabled.has(name)) continue;
        pi.registerTool({ name, label, description,
            parameters: { type: 'object', properties, required, additionalProperties: false },
            execute: (_id, parameters, signal) => post(name, parameters, signal),
        });
    }

}
