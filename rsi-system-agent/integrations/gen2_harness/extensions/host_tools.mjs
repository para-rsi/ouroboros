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
        description: 'After saving checkpoints to /work or /scratch, reserve an idle GPU on this host. End your response to resume the same session there.',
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
}
