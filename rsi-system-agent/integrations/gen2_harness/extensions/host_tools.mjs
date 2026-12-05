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
        description: 'Get remaining research time in seconds, elapsed time, and the best judge-accepted development score.',
        parameters: { type: 'object', properties: {}, additionalProperties: false },
        execute: (_id, parameters, signal) => post('budget_status', parameters, signal),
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
                oof_path: string('Optional workspace-relative out-of-fold predictions'),
                test_pred_path: string('Optional workspace-relative test predictions'),
            },
            required: ['artifact', 'entry'],
            additionalProperties: false,
        },
        execute: (_id, parameters, signal) => post('evaluate_candidate', parameters, signal),
    });
}
