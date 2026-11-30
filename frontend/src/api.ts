export class Api {
  private token = '';
  private session: Promise<void> | null = null;
  async initialize() {
    if (!this.session) {
      this.session = this.get<{token: string}>('/api/session')
        .then(value => { this.token = value.token; })
        .finally(() => { this.session = null; });
    }
    await this.session;
  }
  async get<T>(path: string): Promise<T> {
    const response = await fetch(path, {cache: 'no-store'});
    if (!response.ok) throw new Error(await this.error(response));
    return response.json();
  }
  async post<T>(path: string, value: unknown, keepalive = false): Promise<T> {
    if (!this.token) await this.initialize();
    const token = this.token;
    const send = () => fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json', 'X-MyGI-Token': this.token}, body: JSON.stringify(value), keepalive});
    let response = await send();
    // This exact rejection comes from middleware before the handler runs.
    // Refresh after a server restart; never replay a dispatched/failed action.
    if (response.status === 403 && await this.error(response.clone()) === 'Missing control session token') {
      if (this.token === token) await this.initialize();
      response = await send();
    }
    if (!response.ok) throw new Error(await this.error(response));
    return response.json();
  }
  async frame(path: string) {
    const response = await fetch(path, {cache: 'no-store'});
    if (!response.ok) throw new Error(await this.error(response));
    return {sequence: Number(response.headers.get('X-Frame-Sequence')), blob: await response.blob()};
  }
  private async error(response: Response) {
    try { const body = await response.json(); return typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail); }
    catch { return `${response.status} ${response.statusText}`; }
  }
}
