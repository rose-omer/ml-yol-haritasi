class ViTKayit(ViT):
    def __init__(self, R=4, **kw):
        super().__init__(**kw)
        self.R = R
        self.reg_token = nn.Parameter(torch.zeros(1, R, self.cls_token.shape[-1]))

    def forward(self, x, kayit=None):
        z = self.patch_embed(x)
        cls = self.cls_token.expand(z.shape[0], -1, -1)
        z = torch.cat([cls, z], dim=1) + self.pos_embed          # konum yalnız CLS + yamalara
        reg = self.reg_token.expand(z.shape[0], -1, -1)
        z = torch.cat([z[:, :1], reg, z[:, 1:]], dim=1)          # [CLS, r_1..r_R, yamalar]
        for blok in self.blocks:
            z = blok(z, kayit)
        z = self.norm(z)
        return self.head(z[:, 0])                                # kayıtlar atılır
