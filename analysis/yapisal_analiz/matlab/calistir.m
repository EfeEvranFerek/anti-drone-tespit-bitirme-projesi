% Rapordaki modal sonuc: guncel baski modeli, tam kutle (ilk mod 41,2 Hz)
% PETG-CF: E = 2460 MPa, yogunluk 1,25 g/cm3. Tilt burcu 9 g aluminyum.
% Ag ve sinir kosullari veri klasorunden okunur (SolidWorks C_G_4 calismasi).
clear; kok = fileparts(mfilename('fullpath')); addpath(kok);
a = fullfile(kok,'veri','C_G_4'); b = fullfile(kok,'veri','Baski_tam_kutle');
if ~isfile([a '_dugum.txt']), unzip([a '.zip'],fullfile(kok,'veri')); end
for e1 = {'dugum','eleman','govde','sabit','yd'}, copyfile([a '_' e1{1} '.txt'],[b '_' e1{1} '.txt']); end
% Kapak, koruyucu, kart, vida ve insert kutlesi (g) tasiyan parcaya dagitilir: ad, parca kutlesi, ek kutle
ek = {'Kamera_Besigi',16.5,6.4+0.35+2.6;'Tilt_Catali',40.9,3.4+0.9+3.2;'Sol_Catal_Kolu',20.0,2.4;'Pan_Tablasi',25.6,4.8+1.6+0.3;'Tilt_Enkoder_Braketi',3.9,1.5+1.0+2.4};
L = readlines([a '_malzeme.txt']); f = fopen([b '_malzeme.txt'],'w');
for k = 1:numel(L)
    w = split(strtrim(L(k))); if numel(w) < 5, continue; end
    if w(4) == "1300"
        ro = 1250; for j = 1:5, if startsWith(w(5),ek{j,1}), ro = 1250*(1+ek{j,3}/ek{j,2}); end, end
        w(4) = sprintf('%.3f',ro); w(2) = "2460000000";
    end
    fprintf(f,'%s\n',join(w,' '));
end
fclose(f);
global BURC; BURC = [70e9 9e-3/3.5249e-6];
modal(b,4,[]);   % sonuc: veri/Baski_tam_kutle_modal.mat
enerji           % hangi parca ne kadar esniyor
for e1 = {'dugum','eleman','govde','sabit','yd','malzeme'}, delete([b '_' e1{1} '.txt']); end