import { existsSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '../../../..');
const venv = resolve(root, process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python');
const python = process.env.PYTHON ?? (existsSync(venv) ? venv : 'python3');
const real = process.argv.includes('--real');
const generate = spawnSync(python, [resolve(here, 'make_fixture.py'), ...(real ? ['--real'] : [])], { cwd: root, stdio: 'inherit' });
if (generate.status !== 0) process.exit(generate.status ?? 1);
const args = ['--experimental-strip-types', '--no-warnings', resolve(here, 'check.ts')];
const env = { ...process.env };
if (real) {
  args.push(resolve(root, 'outputs/frontend-parity-real-qa/fixture.json'));
  env.PARITY_REPORT = resolve(root, 'outputs/frontend-parity-real-qa/parity-report.json');
}
process.exit(spawnSync(process.execPath, args, { cwd: root, env, stdio: 'inherit' }).status ?? 1);
