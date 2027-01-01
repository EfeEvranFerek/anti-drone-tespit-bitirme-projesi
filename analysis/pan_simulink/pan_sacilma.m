function D = pan_sacilma()
% PAN_SACILMA  J_L 3,00e-4 -> 2,98e-4 farkinin etkisi mi, gurultu sacilmasi mi?
%   (a) 20 gurultu tohumu, uc atalet: eslestirilmis kalici RMS ve ortalama hata
%   (b) tek tohum, J_L 2,90-3,10e-4 taramasi: egilim var mi?
%   (c) tek tohum, J_L = 3,00e-4*(1 + 1e-4): cok kucuk degisim bile sonucu oynatir mi?
%   (d) enkoder nicemlemesi ihmal edilirse (24 bit) fark kalkar mi?
d2r = pi/180;  P0 = pan_parametreler();  px = P0.piksel_deg;
O = struct('alpha',0.4,'interp',1,'tau_pred',0.038+0.0022,'tau_f',0.05,'gate',2*d2r,'Tend',3);
D.JL = [2.2e-3 3.0e-4 2.98e-4];  D.tohum = 1:20;
for i = 1:3
    for q = D.tohum, D.a(i,q,:) = kos(D.JL(i), O, 'seed', q, px); end
    r = squeeze(D.a(i,:,:));
    fprintf('(a) J_L %.2e: RMS %.3f ± %.3f px [%.2f %.2f]   ort %.3f ± %.3f px   tepe %.2f ± %.2f derece\n', ...
        D.JL(i), mean(r(:,1)), std(r(:,1)), min(r(:,1)), max(r(:,1)), mean(r(:,2)), std(r(:,2)), mean(r(:,3)), std(r(:,3)));
end
f = D.a(3,:,1) - D.a(2,:,1);
fprintf('(a) eslestirilmis RMS farki (2,98 - 3,00): %.3f ± %.3f px (std), ortalamanin std hatasi %.3f px, tohum 1: %.3f px\n', ...
    mean(f), std(f), std(f)/sqrt(numel(f)), f(1));
D.tar = (2.90:0.02:3.10)*1e-4;
for i = 1:numel(D.tar), D.b(i,:) = kos(D.tar(i), O, 'seed', 1, px); end
fprintf('(b) J_L [1e-4]:'); fprintf(' %6.2f', D.tar*1e4); fprintf('\n(b) RMS [px]  :'); fprintf(' %6.2f', D.b(:,1)); fprintf('\n');
D.c = kos(3.0e-4*(1+1e-4), O, 'seed', 1, px);
fprintf('(c) J_L = 3,0003e-4, tohum 1: RMS %.2f px\n', D.c(1));
O24 = O;  O24.enc_bits = 24;
D.d = [kos(3.0e-4, O24, 'seed', 1, px); kos(2.98e-4, O24, 'seed', 1, px)];
fprintf('(d) 24 bit enkoder, tohum 1: 3,00e-4 -> %.3f px, 2,98e-4 -> %.3f px\n', D.d(1,1), D.d(2,1));
save('sacilma.mat','D');
end

function m = kos(JL, O, ad, deger, px)
O.(ad) = deger;  P = pan_parametreler(JL, O);
in = Simulink.SimulationInput('pan_ekseni');  out = sim(in.setVariable('P', P));
x = out.get('x').Data;  tg = out.get('tgt');  t = tg.Time;  tgt = tg.Data(:);
if size(x,1) ~= numel(t), x = squeeze(x).'; end
e = (tgt - x(:,3))*180/pi;  k = t > P.t0 + 1;
m = [sqrt(mean(e(k).^2))/px, mean(e(k))/px, max(abs(e(t > P.t0)))];
end
