function S = pan_analiz(JLyeni, klasor)
% PAN_ANALIZ  Final raporu Bolum 5.3 icin tum kosulari calistirir, sekilleri
% 'klasor' altina yazar ve ozet tabloyu ekrana basar.
%   S = pan_analiz                 yeni yerlesim J_L = 2,98e-4 kg*m^2 (CAD, 1 Oca 2027)
%   S = pan_analiz(3.0e-4,'eski')  ara rapordaki degerle tekrar uretim denetimi
%   Piksel olcegi pan_parametreler.m'deki P.piksel_deg'den alinir
%   (8 mm mercek: 0,0215 derece/piksel). Kamera gurultusu de bu olcekte.
%   Sure: ~60 kosu, makineye gore 5-10 dakika.

if nargin < 1, JLyeni = 2.98e-4; end
if nargin < 2, klasor = 'sekiller'; end
mdl = 'pan_ekseni';
if ~bdIsLoaded(mdl)
    if exist([mdl '.slx'],'file'), load_system(mdl); else, pan_model_olustur(); end
end
if ~exist(klasor,'dir'), mkdir(klasor); end
kaydet('', klasor);                     % sekil klasorunu ayarla
d2r = pi/180;
P0  = pan_parametreler();
px  = P0.piksel_deg;                   % derece / piksel
yari_gor = 640*px;                     % yatay yari gorus alani [derece]
fprintf('Piksel olcegi: %.4f °/px, yari gorus alani %.1f°, kamera gurultusu %.1f px = %.4f°\n', ...
    px, yari_gor, P0.cam_px, P0.cam_px*px);
JLs  = [2.2e-3, JLyeni];
JLad = {'Ön tasarım, J_L = 2,20·10^{-3}', ['Yeni yerleşim, J_L = ' strrep(sprintf('%.2f',JLyeni*1e4),'.',',') '·10^{-4}']};

SPEC  = struct('alpha',0.4);                                  % ilk tanim
ONERI = struct('alpha',0.4,'interp',1,'tau_pred',0.038+0.0022, ...
               'tau_f',0.05,'gate',2*d2r);                    % onerilen duzeltmeler

% ---------- 1) Dogrusal modal analiz + frekans yaniti ----------
f = logspace(0, 3, 2000);  figure('Name','Rezonans');
for i = 1:2
    P = pan_parametreler(JLs(i));
    [fm, G] = dogrusal(P, f);
    S.modlar(i,:) = fm;
    semilogx(f, 20*log10(abs(G))); hold on;
    fprintf('%s: modlar %.1f Hz ve %.1f Hz, atalet orani J_L/(J_m N^2) = %.1f\n', ...
        JLad{i}, fm(1), fm(2), P.JL/(P.Jm*P.N^2));
end
grid on; xlabel('Frekans [Hz]'); ylabel('|\theta_L/\theta_{komut}| [dB]');
legend(JLad,'Location','southwest');
kaydet('sekil_rezonans');

% ---------- 2) Rampa: ilk tanim vs oneri ----------
figure('Name','Rampa');  k = 0;  cfg = {SPEC, ONERI};  cad = {'ilk tanım','öneri'};
for i = 1:2
    for c = 1:2
        P = pan_parametreler(JLs(i), birles(cfg{c}, struct('Tend',3)));
        r = calistir(P);  m = metrik(r, P);
        k = k + 1;  S.rampa(k) = m;  S.rampa_ad{k} = [JLad{i} ', ' cad{c}];
        plot(r.t, (r.tgt - r.thL)/d2r); hold on;
        fprintf('Rampa  %-24s %-10s RMS %.3f° (%.1f px)  ort %.3f° (%.1f px)  tepe %.2f° (%.0f px)\n', ...
            JLad{i}, cad{c}, m.rms, m.rms/px, m.ort, m.ort/px, m.tepe, m.tepe/px);
    end
end
grid on; ylim([-2 8]); xlabel('t [s]'); ylabel('takip hatası \psi_{hedef}-\theta_L [°]');
legend(S.rampa_ad,'Location','northeast');
kaydet('sekil_rampa_karsilastirma');

% Rampa yaniti (oneri), alt grafik piksel
figure('Name','Rampa yaniti');
for i = 1:2
    P = pan_parametreler(JLs(i), birles(ONERI, struct('Tend',3)));
    r = calistir(P);
    subplot(2,1,1); plot(r.t, r.thL/d2r); hold on;
    subplot(2,1,2); plot(r.t, (r.tgt - r.thL)/d2r/px); hold on;
end
subplot(2,1,1); plot(r.t, r.tgt/d2r,'k--'); grid on; ylabel('açı [°]');
legend([JLad, {'hedef'}],'Location','northwest');
subplot(2,1,2); grid on; ylim([-10 10]); xlabel('t [s]');
ylabel('hata [piksel]');
text(1.0, 8.2, strrep(sprintf('başlangıç tepesi ≈%.0f piksel (%.1f°), ölçek dışı', S.rampa(4).tepe/px, S.rampa(4).tepe),'.',','),'FontName','Times New Roman','FontSize',10);
kaydet('sekil_4_8_rampa');

% ---------- 3) Basamak 5 derece: kapi acik/kapali ----------
figure('Name','Basamak');
gad = {'kapı yok','kapı 2°'};  gv = [inf, 2*d2r];  lg = {};
for i = 1:2
    for g = 1:2
        P = pan_parametreler(JLs(i), birles(ONERI, struct('ramp_rate',0,'step_amp',5*d2r,'gate',gv(g),'Tend',2)));
        r = calistir(P);
        plot(r.t, r.thL/d2r); hold on;  lg{end+1} = [JLad{i} ', ' gad{g}]; %#ok<AGROW>
        fprintf('Basamak %-24s %-9s asim %.2f°\n', JLad{i}, gad{g}, max(r.thL(r.t > P.t0))/d2r - 5);
    end
end
plot(r.t, r.tgt/d2r, 'k--'); lg{end+1} = 'hedef';
grid on; xlabel('t [s]'); ylabel('\theta_L [°]'); legend(lg,'Location','northeast'); kaydet('sekil_basamak');

% ---------- 4) alfa taramasi ----------
alfalar = [0.2 0.25 0.3 0.4 0.5 0.6];  tohum = 1:2;
S.alfa = alfalar;  S.alfa_rms = zeros(2, numel(alfalar));  S.alfa_tepe = S.alfa_rms;
for i = 1:2
    for a = 1:numel(alfalar)
        v = zeros(numel(tohum),2);
        for s = tohum
            P = pan_parametreler(JLs(i), birles(ONERI, struct('alpha',alfalar(a),'seed',s,'Tend',3)));
            m = metrik(calistir(P), P);  v(s,:) = [m.rms, m.tepe];
        end
        S.alfa_rms(i,a) = mean(v(:,1));  S.alfa_tepe(i,a) = mean(v(:,2));
    end
end
figure('Name','alfa');
yyaxis left;  plot(alfalar, S.alfa_rms(1,:)/px,'-o', alfalar, S.alfa_rms(2,:)/px,'-^');
ylabel('kalıcı RMS hata [piksel]');
yyaxis right; plot(alfalar, S.alfa_tepe(1,:),'--o', alfalar, S.alfa_tepe(2,:),'--^');
ylabel('başlangıç tepe hatası [°]');
grid on; xlabel('\alpha');
xline(0.4,':','seçilen','LabelOrientation','horizontal','LabelVerticalAlignment','top','FontName','Times New Roman','FontSize',10);
legend('RMS, ön tasarım','RMS, yeni yerleşim','tepe, ön tasarım','tepe, yeni yerleşim','Location','northeast'); kaydet('sekil_alfa_tarama');
fprintf('\nalfa   beta     RMS[px] (ön / yeni)    RMS[°] (ön / yeni)    tepe[°] (ön / yeni)\n');
for a = 1:numel(alfalar)
    fprintf('%.2f  %.4f   %5.2f / %5.2f          %.3f / %.3f          %.2f / %.2f\n', ...
        alfalar(a), alfalar(a)^2/(2-alfalar(a)), S.alfa_rms(1,a)/px, S.alfa_rms(2,a)/px, ...
        S.alfa_rms(1,a), S.alfa_rms(2,a), S.alfa_tepe(1,a), S.alfa_tepe(2,a));
end

% ---------- 5) Enkoder hizli dongude (adim kacirma) ----------
figure('Name','Hizli enkoder dongusu');
for i = 1:2
    P = pan_parametreler(JLs(i), birles(ONERI, struct('tau_c',0.02,'tau_f',0,'Tend',3)));
    r = calistir(P);
    plot(r.t, (r.thc - r.thm)*P.Nr/(2*pi)); hold on;
end
yline([-0.5 0.5],'k:'); grid on; xlabel('t [s]'); ylabel('yük açısı [elektriksel tur]');
legend(JLad,'Location','northwest');
kaydet('sekil_hizli_dongu_adim_kacirma');

% ---------- 6) k_theta duyarliligi ----------
kat = [0.25 0.5 1 2 4];  S.ktab = zeros(numel(kat), 7);
fprintf('\nk_theta   mod(ön/yeni) Hz    RMS° (ön/yeni)    RMS px (ön/yeni)    hızlı döngü tur (ön/yeni)\n');
for q = 1:numel(kat)
    O = birles(ONERI, struct('Tend',3,'f_ref',32*sqrt(kat(q))));
    F = birles(O, struct('tau_c',0.02,'tau_f',0));
    rr = zeros(2,3);
    for i = 1:2
        P = pan_parametreler(JLs(i), O);
        fm = dogrusal(P, 1);  rr(i,1) = fm(1);
        m1 = metrik(calistir(P), P);    rr(i,2) = m1.rms;
        PF = pan_parametreler(JLs(i), F);
        m2 = metrik(calistir(PF), PF);  rr(i,3) = m2.yukaci;
    end
    S.ktab(q,:) = [P.ktheta, rr(1,1), rr(2,1), rr(1,2), rr(2,2), rr(1,3), rr(2,3)];
    fprintf('%6.0f    %5.1f / %5.1f      %.3f / %.3f      %4.1f / %4.1f          %5.1f / %5.1f\n', ...
        P.ktheta, rr(1,1), rr(2,1), rr(1,2), rr(2,2), rr(1,2)/px, rr(2,2)/px, rr(1,3), rr(2,3));
end
end

% ======================= yardimcilar =======================
function r = calistir(P)
in  = Simulink.SimulationInput('pan_ekseni');
in  = in.setVariable('P', P);
out = sim(in);
[t, tgt] = al(out,'tgt');  [~, x] = al(out,'x');  [~, thc] = al(out,'thc');
n = min([numel(t), size(x,1), numel(thc)]);
r.t = t(1:n);  r.tgt = tgt(1:n);  r.thm = x(1:n,1);  r.thL = x(1:n,3);  r.thc = thc(1:n);
end

function [t, d] = al(out, ad)
ts = out.get(ad);  t = ts.Time;  d = ts.Data;
if ndims(d) == 3, d = reshape(permute(d,[3 1 2]), size(d,3), []); end
if size(d,1) ~= numel(t), d = d.'; end
end

function m = metrik(r, P)
d2r = pi/180;  e = (r.tgt - r.thL)/d2r;
k = r.t > P.t0 + 1.0;                     % kalici bolge
m.rms  = sqrt(mean(e(k).^2));  m.ort = mean(e(k));
m.tepe = max(abs(e(r.t > P.t0)));
m.yukaci = max(abs(r.thc - r.thm))*P.Nr/(2*pi);
end

function [fm, G] = dogrusal(P, f)
% Dogrusal iki kutle + manyetik yay: x = [th_m; th_L]
km = P.Tpk*P.Nr;  k = P.ktheta;  c = P.ctheta;  N = P.N;
M = diag([P.Jm, P.JL]);
K = [km + k/N^2, -k/N; -k/N, k];
C = [P.bm + c/N^2, -c/N; -c/N, P.bL + c];
F = [km; 0];
w = sqrt(sort(real(eig(M\K))));  fm = w.'/(2*pi);
G = zeros(size(f));
for i = 1:numel(f)
    s = 1j*2*pi*f(i);
    X = (M*s^2 + C*s + K) \ F;
    G(i) = X(2)*N;
end
end

function s = birles(a, b)
s = a;  fn = fieldnames(b);
for i = 1:numel(fn), s.(fn{i}) = b.(fn{i}); end
end

function kaydet(ad, yeni)
persistent kl
if nargin > 1, kl = yeni; return; end
sekil_bicimle(gcf);
exportgraphics(gcf, fullfile(kl, [ad '.png']), 'Resolution', 300);
end
