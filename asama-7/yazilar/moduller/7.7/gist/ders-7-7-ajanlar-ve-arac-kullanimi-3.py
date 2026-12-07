def isle(self, satir):
    try:
        m = json.loads(satir)
    except json.JSONDecodeError:
        return self._hata(None, -32700, "Parse error")
    if not isinstance(m, dict) or m.get("jsonrpc") != "2.0" or "method" not in m:
        return self._hata(m.get("id") if isinstance(m, dict) else None, -32600, "Invalid Request")
    yontem, p = m["method"], m.get("params") or {}
    if "id" not in m:                                    # bildirim: yanıt verilmez
        if yontem == "notifications/initialized":
            self.baslatildi = True
        return None
    id_ = m["id"]
    if yontem == "initialize":
        sonuc = {"protocolVersion": self.SURUM,
                 "capabilities": {"tools": {"listChanged": False}, "resources": {}, "prompts": {}},
                 "serverInfo": {"name": "ders0026", "version": "1.0"}}
    elif yontem == "tools/list":
        sonuc = {"tools": [{"name": a, "description": t["aciklama"], "inputSchema": t["sema"],
                            **({"annotations": t["ek"]} if t.get("ek") else {})}
                           for a, t in self.araclar.items()]}
    elif yontem == "tools/call":
        ad, arg = p.get("name"), p.get("arguments")
        if ad not in self.araclar or not isinstance(arg, dict):
            return self._hata(id_, -32602, f"Invalid params: {ad}")
        try:
            metin, hata = self.araclar[ad]["islev"](**arg), False
        except Exception as e:                           # araç hatası: JSON-RPC hatası değil, isError
            metin, hata = f"HATA: {e}", True
        sonuc = {"content": [{"type": "text", "text": metin}], "isError": hata}
