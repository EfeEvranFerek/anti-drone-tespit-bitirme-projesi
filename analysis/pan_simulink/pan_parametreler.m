function P = pan_parametreler(JL, degisiklik)
% PAN_PARAMETRELER  Tek gimbal ekseni (pan) Simulink modeli parametreleri.
%   P = pan_parametreler(JL)               yuk ataleti JL [kg*m^2]
%   P = pan_parametreler(JL, struct(...))  alanlari ezerek (ornek: alpha, interp)
%
% Tum acilar CIKIS EKSENI tarafinda [rad], motor acisi motor milinde [rad].
% Turetilen alanlar (ktheta, ctheta, qmu, qenc) EN SON hesaplanir; o yuzden
% degisiklikleri her zaman ikinci argumanla verin, P'yi elle degistirmeyin.

if nargin < 1 || isempty(JL), JL = 2.2e-3; end
if nargin < 2, degisiklik = struct(); end
d2r = pi/180;

% --- Adim motoru 17HS3401 + TMC2209 (akim kontrollu, elektrik dinamigi ihmal) ---
P.Nr    = 50;          % rotor dis sayisi (200 adim/tur)
P.Jm    = 34e-7;       % rotor ataleti 34 g*cm^2 [kg*m^2]
P.Tpk   = 0.215;       % tepe tork [N*m]: 28 N*cm @1,3 A iki faz -> 1,0 A rms mikroadim
P.usteps= 16;          % mikroadim
P.bm    = 5e-5;        % motor viskoz sonum [N*m*s/rad]  (VARSAYIM)

% --- Kayisli aktarma GT2 20/60 ---
P.N      = 3;
P.JL_ref = 2.2e-3;     % on simulasyondaki yuk ataleti
P.f_ref  = 32;         % on simulasyonda gorulen mod [Hz]
P.zeta_b = 0.03;       % kayis sonum orani (VARSAYIM - olculmeli)

% --- Yuk ---
P.JL    = JL;
P.bL    = 1e-4;        % rulman viskoz [N*m*s/rad]   (VARSAYIM)
P.Tc    = 0.005;       % Coulomb surtunme, kablo dahil [N*m] (VARSAYIM)
P.w_eps = 0.01;        % sign() yerine tanh(w/w_eps) [rad/s]

% --- Enkoder AS5600 ---
P.enc_delay = 2.2e-3;  % en kotu durum gecikme [s]
P.enc_sigma = 0.02*d2r;
P.enc_bits  = 12;

% --- Kamera / dis dongu ---
P.piksel_deg = atand(3e-3/8);    % 8 mm mercek, 3 um piksel (OV9281) -> 0,0215 derece/piksel
P.cam_px     = 0.5;              % piksel gurultusu [px] (VARSAYIM); radyan karsiligi asagida turetilir
P.tau_d     = 0.038;   % pozlama -> komutun MCU'ya varisi [s]
P.tau_pred  = 0.038;   % ileri tasima suresi (spesifikasyon: = tau_d)
P.alpha     = 0.5;
P.gate      = inf;     % yenilik kapisi [rad]; inf = kapali

% --- Ic dongu (1 kHz) ---
P.Kp    = 15;          % profil konum kazanci [1/s]
P.Kv    = 60;          % profil hiz kazanci [1/s]
P.vmax  = 200*d2r;  P.amax = 2000*d2r;  P.jmax = 50000*d2r;
P.ff    = 1;           % omega_hat hiz ileri beslemesi (1/0)
P.interp= 0;           % 60 Hz komutun 1 kHz'de omega_hat ile ara degerlenmesi (1/0)
P.tau_c = 0.2;         % enkoder duzeltme zaman sabiti [s]
P.tau_f = 0;           % duzeltme hatasi alcak geciren filtre [s]; 0 = yok

% --- Ornekleme / cozucu ---
P.Ts_in  = 1e-3;
P.Ts_out = 1/60;
P.h      = 1/60000;    % sabit adim (1 kHz ve 60 Hz'in ortak katsayisi)

% --- Test girisi ---
P.ramp_rate = 72*d2r;  % [rad/s]
P.step_amp  = 0;       % [rad]
P.t0        = 0.2;     % giris baslangici [s]
P.Tend      = 2.0;
P.seed      = 1;

% --- Ezmeler ---
f = fieldnames(degisiklik);
for i = 1:numel(f), P.(f{i}) = degisiklik.(f{i}); end

% --- Turetilenler ---
% Spesifikasyondaki formul: f_r = 1/(2*pi)*sqrt(k/JL)  -> motor kilitli varsayimi
P.ktheta = P.JL_ref*(2*pi*P.f_ref)^2;               % [N*m/rad] cikis ekseninde
P.ctheta = 2*P.zeta_b*sqrt(P.ktheta*P.JL_ref);      % [N*m*s/rad]
P.qmu    = 2*pi/(200*P.usteps);                     % mikroadim (motor mili) [rad]
P.qenc   = 2*pi/2^P.enc_bits;
P.nd_enc = round(P.enc_delay/P.Ts_in);
P.cam_sigma = P.cam_px*P.piksel_deg*d2r;            % kamera gurultusu [rad]
end
