function H = pan_hizlanma(klasor)
% PAN_HIZLANMA  Hizlanma suresi T = 0,1 s ve 0,2 s'nin kilitlenmeye (PG-08) etkisi.
%   T, 0 -> 150 derece/s hizlanma suresidir. Profil ureteci sabit sarsintili
%   (ucgen ivme) S-egrisine gore sinirlanir:
%       amax = 2*V/T,   jmax = 2*amax/T      (V = 150 derece/s)
%   Tepe ivme, 1-cos ivmeli S-egrisininkiyle aynidir (T=0,1 s: 52 rad/s^2).
%   Her T iki kazanc takimiyla kosulur:
%     sabit   : Kp = 15, Kv = 60 (degismedi)
%     uyarli  : T=0,1 s icin Kp = 15, Kv = 30;  T=0,2 s icin Kp = 7, Kv = 20
%               (Kp 4-15, Kv 15-60 izgarasinda Python referans modeliyle secildi;
%               olcut: iki senaryodaki en uzun kilitlenme suresinin en kucugu)
%   Kilitlenme: hedef goruntuye girdikten sonra |hata|'nin 0,5 derecelik bandin
%   icine girip kosu sonuna kadar bir daha cikmadigi an. (Calisma tanimi.)
if nargin < 1, klasor = 'sekiller'; end
if ~bdIsLoaded('pan_ekseni'), load_system('pan_ekseni'); end
d2r = pi/180;  JL = 2.98e-4;  P0 = pan_parametreler(JL);  px = P0.piksel_deg;  V = 150*d2r;
ONERI = struct('alpha',0.4,'interp',1,'tau_pred',0.038+0.0022,'tau_f',0.05,'gate',2*d2r,'Tend',3);
pr = @(T) struct('amax',2*V/T,'jmax',4*V/T^2);
K = {'mevcut sinirlar',        struct();
     'T=0,1 sabit kazanc',     pr(0.1);
     'T=0,2 sabit kazanc',     pr(0.2);
     'T=0,1 uyarli kazanc',    birles(pr(0.1), struct('Kp',15,'Kv',30));
     'T=0,2 uyarli kazanc',    birles(pr(0.2), struct('Kp',7,'Kv',20))};
SN = {'merkezden 72',  struct();
      'kenardan giris',struct('step_amp',13*d2r,'ramp_rate',-72*d2r)};
tohum = 1:10;  bant = [0.25 0.5 1];
fprintf('\n--- Hiz referansi 0->150 derece/s, yalniz profil ureteci ---\n');
for k = 1:size(K,1)
    P = pan_parametreler(JL, birles(ONERI, K{k,2}));
    [t90, t100, asim] = profil(P, V);
    H.profil(k,:) = [P.amax, P.jmax, P.Kp, P.Kv, t90, t100, asim/d2r];
    fprintf('%-22s amax %5.1f rad/s2  jmax %6.0f rad/s3  Kp %4.1f Kv %4.1f  t(%%90) %.3f s  t(%%100) %.3f s  hiz asimi %.1f derece/s\n', ...
        K{k,1}, P.amax, P.jmax, P.Kp, P.Kv, t90, t100, asim/d2r);
end
fprintf('\n--- Kilitlenme (10 tohum: ort [en kucuk en buyuk]) ---\n');
for s = 1:size(SN,1)
    for k = 1:size(K,1)
        for q = tohum
            P = pan_parametreler(JL, birles(birles(ONERI, K{k,2}), birles(SN{s,2}, struct('seed',q))));
            r = calistir(P);  e = (r.tgt - r.thL)/d2r;  i0 = r.t >= P.t0 + 1e-9;
            for b = 1:3
                j = find(i0 & abs(e) > bant(b), 1, 'last');
                H.kilit(s,k,q,b) = r.t(j) + P.Ts_in - P.t0;
                if r.t(end) - r.t(j) < 0.1, H.kilit(s,k,q,b) = NaN; end      % kilitlenmedi
            end
            H.tepe(s,k,q) = max(abs(e(i0)));
            i1 = r.t > P.t0 + 1;  H.rms(s,k,q) = sqrt(mean(e(i1).^2))/px;
            H.disari(s,k,q) = 100*mean(abs(e(i0)) > 640*px);
            H.yukaci(s,k,q) = max(abs(r.thc - r.thm))*P.Nr/(2*pi);
            if q == 1, H.e{s,k} = e;  H.t = r.t; end
        end
        L = squeeze(H.kilit(s,k,:,:));
        fprintf('%-15s %-22s 0,5: %.3f [%.3f %.3f]  0,25: %.3f  1,0: %.3f  tepe %.2f derece  RMS %.2f px [%.2f %.2f]  kadraj disi %%%.1f  yuk acisi %.3f tur\n', ...
            SN{s,1}, K{k,1}, mean(L(:,2)), min(L(:,2)), max(L(:,2)), mean(L(:,1)), mean(L(:,3)), ...
            mean(H.tepe(s,k,:)), mean(H.rms(s,k,:)), min(H.rms(s,k,:)), max(H.rms(s,k,:)), mean(H.disari(s,k,:)), max(H.yukaci(s,k,:)));
    end
end
fprintf('\n--- Hizli hedef: yenilik kapisinin siniri (kapi/Ts = 2*60 = 120 derece/s) ---\n');
hz = [72 100 115 125 150];  kp = [2 4 inf];
for h = 1:numel(hz)
    for g = 1:numel(kp)
        P = pan_parametreler(JL, birles(ONERI, struct('ramp_rate',hz(h)*d2r,'gate',kp(g)*d2r)));
        r = calistir(P);  e = (r.tgt - r.thL)/d2r;  i1 = r.t > P.t0 + 1;
        j = find(abs(e) > 0.5, 1, 'last');  tk = r.t(j) + 1e-3 - P.t0;
        if r.t(end) - r.t(j) < 0.1, tk = NaN; end
        H.hizli(h,g,:) = [tk, max(abs(e)), sqrt(mean(e(i1).^2))/px];
        fprintf('hedef %3d derece/s  kapi %3g  kilit %.3f s  tepe %.1f derece  kalici RMS %.1f px\n', hz(h), kp(g), H.hizli(h,g,:));
    end
end
H.ad = K(:,1);  H.sn = SN(:,1);  H.hz = hz;  H.kp = kp;
% ---- sekil ----
figure('Name','Hizlanma');  yr = 640*px;  yl = {'(a) merkezden 72 °/s','(b) kenardan giriş'};
for s = 1:2
    subplot(2,1,s);  hold on;
    plot(H.t - P0.t0, H.e{s,4}, H.t - P0.t0, H.e{s,5}, H.t - P0.t0, H.e{s,3});
    yline([-yr yr], 'k--');  grid on;  xlim([0 1.5]);  ylim([-25 25]);
    ylabel('takip hatası [°]');  xlabel(['hedefin görünmesinden sonra geçen süre [s]   ' yl{s}]);
end
legend({'T = 0,1 s, uyarlanmış kazanç','T = 0,2 s, uyarlanmış kazanç','T = 0,2 s, değişmeyen kazanç','görüş alanı sınırı'},'Location','northeast');
sekil_bicimle(gcf);
exportgraphics(gcf, fullfile(klasor,'sekil_hizlanma_suresi.png'), 'Resolution', 300);
end

function [t90, t100, asim] = profil(P, V)
vp = 0; ap = 0; n = 2000; v = zeros(n,1);
for i = 1:n
    ades = min(max(P.Kv*(V - vp), -P.amax), P.amax);
    ap = ap + min(max(ades - ap, -P.jmax*P.Ts_in), P.jmax*P.Ts_in);
    vp = vp + ap*P.Ts_in;  v(i) = vp;
end
t90 = find(v >= 0.9*V, 1)*P.Ts_in;  t100 = find(v >= 0.99*V, 1)*P.Ts_in;  asim = max(v) - V;
end

function r = calistir(P)
in = Simulink.SimulationInput('pan_ekseni');  in = in.setVariable('P', P);  out = sim(in);
[t, tgt] = al(out,'tgt');  [~, x] = al(out,'x');  [~, thc] = al(out,'thc');
n = min([numel(t), size(x,1), numel(thc)]);
r.t = t(1:n);  r.tgt = tgt(1:n);  r.thm = x(1:n,1);  r.thL = x(1:n,3);  r.thc = thc(1:n);
end

function [t, d] = al(out, ad)
ts = out.get(ad);  t = ts.Time;  d = ts.Data;
if ndims(d) == 3, d = reshape(permute(d,[3 1 2]), size(d,3), []); end
if size(d,1) ~= numel(t), d = d.'; end
end

function s = birles(a, b)
s = a;  fn = fieldnames(b);
for i = 1:numel(fn), s.(fn{i}) = b.(fn{i}); end
end
