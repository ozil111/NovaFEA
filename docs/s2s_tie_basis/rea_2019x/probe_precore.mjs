// Focused REA investigation. Uses the installed public launcher; no configuration edits.
import { createRequire } from 'node:module';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';

const packageRoot = process.argv[2];
if (!packageRoot) throw new Error('Pass the installed rea-agents package root.');
const require = createRequire(path.join(packageRoot, 'package.json'));
const { Client } = require('@modelcontextprotocol/client');
const { StdioClientTransport } = require('@modelcontextprotocol/client/stdio');
const output = path.resolve(import.meta.dirname, 'precore');
await mkdir(output, { recursive: true });
const transport = new StdioClientTransport({
  command: process.execPath,
  args: [path.join(packageRoot, 'scripts/rea.mjs'), '--mcp'],
  env: {
    ...process.env,
    GHIDRA_INSTALL_DIR: 'F:/Programs/Ghidra/ghidra_12.1.4_PUBLIC',
    JAVA_HOME: 'F:/Programs/JDK',
    REA_GHIDRA_STARTUP_TIMEOUT_MS: '900000',
    REA_GHIDRA_DISABLED_ANALYZERS: 'Non-Returning Functions - Discovered,Decompiler Switch Analysis',
  },
  stderr: 'inherit',
});
const client = new Client({ name: 'novafea-s2s-tie-research', version: '1.0.0' });
async function call(name, args, file) {
  console.log(new Date().toISOString(), name, JSON.stringify(args));
  const result = await client.callTool({ name, arguments: args }, { timeout: 900000 });
  await writeFile(path.join(output, file), JSON.stringify(result, null, 2));
  if (result.isError) throw new Error('REA error; see ' + file);
  console.log('Saved', file);
}
try {
  await client.connect(transport);
  await call('open_binary', {
    path: 'D:/Program Files/Dassault Systemes/SimulationServices/V6R2019x/win_b64/code/bin/ABQSMAPreCore.dll',
  }, 'open.json');
  await call('procedure_pseudo_code', { procedure: '0x181752050' }, 'pre_tieweights.json');
  await call('procedure_callees', { procedure: '0x181752050' }, 'pre_tieweights_callees.json');
  await call('procedure_pseudo_code', { procedure: '0x18174d9a0' }, 'pre_tiesurfnodeint.json');
  await call('procedure_pseudo_code', { procedure: '0x1811e7bd0' }, 'pre_formtierecord.json');
  await call('export_evidence_bundle', { path: path.join(output, 'evidence.json') }, 'export.json');
} finally {
  try { await client.callTool({ name: 'close_binary', arguments: {} }); } catch {}
  await client.close();
}
