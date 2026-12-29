/*
 * KOPYA: "Takip Eden Kamera/cad/kamera_yatagi.scad" dosyasindan 25 Ekim 2026'da
 * alindi. BEY-STAR kendi basina calissin diye burada; oradaki degisiklikler
 * buraya kendiliginden gelmez.
 * Basilan yatak o yazicinin olculeriyle sikti oturdu - ayni yazici ve ayarla basin.
 *
 * Logitech C270 kamera yatagi  -  pan-tilt kafasi icin
 *
 * TASARIM KARARLARI
 *
 * 1. GOVDEYI SARMIYORUZ, IKI UCUNDAN TUTUYORUZ.
 *    Kamera arkaya dogru daraliyor ama EGRISEL daraliyor. Egriyi taklit
 *    etmek icin 6-7 farkli derinlikte kesit olcmek gerekirdi, her biri hata
 *    kaynagi olurdu. Yerine: bilmedigimiz yuzeye hic dokunmuyoruz, kesin
 *    bildigimiz uc referanstan konumluyoruz:
 *      - on yuzey  (71 x 31, duz)
 *      - arka yuzey (58 x 22, duz)
 *      - mentese cikintisi (O6.5 x 7, ekseni yatay)
 *
 * 2. ALTI SERBESTLIK DERECESININ HEPSI KISITLI
 *      one    -> on cikinti (lip)        geriye -> arka duvar
 *      asagi  -> taban + mentese kanali  yukari -> kapak kamasi
 *      yanlara-> yan duvarlar            donme  -> mentese yarigi
 *
 * 3. SILUET KAMERANIN BICIMINI TAKIP EDIYOR.
 *    Govde onde genis, arkaya dogru daralan, koseleri yuvarlak tek bir
 *    hacim. Vida gobekleri ayri cubuklar degil, bu hacme kaynasmis.
 *    Ust kenarlarda pah var. Amac: parcanin "kesilmis" degil "tasarlanmis"
 *    gorunmesi.
 *
 * PARCALAR (`parca` degiskeni):
 *   "yatak" | "kapak" | "hepsi" | "test"
 */

parca = "hepsi";

/* ---------------------------------------------------------------- olculer */

// --- Kamera (olculdu, klips sokulmus) ---
on_genislik    = 71.0;
on_yukseklik   = 31.0;
arka_genislik  = 58.0;
arka_yukseklik = 22.0;
derinlik       = 18.0;

// --- Mentese cikintisi (arka yuzeyde, ekseni YATAY) ---
mentese_cap          = 6.5;
mentese_uzunluk      = 7.0;    // soldan saga (olcum: A=30, B=37)
mentese_tasma        = 6.5;    // arka yuzeyden disari tasma
mentese_sag_uc       = 30.0;   // sag kenardan silindirin sag ucuna
mentese_eksen_alttan = 9.0;    // alt kenardan eksen yuksekligine

// --- Kablo cikisi (arka yuzeyde) ---
kablo_cap    = 3.0;
kablo_sagdan = 8.0;
kablo_alttan = 14.0;

/* ------------------------------------------------------------- toleranslar */

bosluk     = 0.4;   // kamerayi KONUMLAYAN yuzeylerde (mentese, on cikinti)
                    // Mentese kanali bu degerle TAM oturdu - dokunma.

// Yan duvarlar kamerayi KONUMLAMIYOR - yanal konumlamayi mentese yarigi
// yapiyor. 1.0 mm yeterli; sikisma yan taraftan degil DERINLIKTEN geliyordu.
yan_bosluk = 1.0;
kablo_bosluk = 3.0;

duvar = 2.8;
// Taban 4 mm: montaj vidalarinin basi icin 2.4 mm'lik cep aciliyor, altta
// yine de 1.6 mm malzeme kalmali.
taban = 4.0;

on_cerceve_kalin = 3.0;
on_lip = 5.0;       // on acikligin kamera kesitinden iceri girmesi
arka_duvar_kalin = mentese_tasma + 3.2;

/*
 * DERINLIK PAYI
 * Ilk basimda sikisma buradan geliyordu: cep tam 18 mm, kameranin derinligi
 * de 18 mm -> sifir pay. Kamera on cerceve ile arka duvar arasina kisiliyor,
 * takmak da cikarmak da zor oluyordu.
 *
 * Pay ONE veriliyor: on cerceve one kaydiriliyor, arka duvar ve mentese
 * kanali yerinde kaliyor. Boylece kamera fore-aft konumunu MENTESEDEN aliyor
 * (silindir kendi kanalinda oturuyor), on cerceve sadece one kacmayi
 * engelliyor - artik kamerayi sikistirmiyor.
 */
derinlik_bosluk = 1.5;

/* --------------------------------------------------------------- gorunum */

kose_r  = 5.0;      // plan gorunusteki kose yaricapi
pah     = 1.2;      // ust kenar pahi
gobek_r = 3.8;      // vida gobegi yaricapi

/* ---------------------------------------------------------------- vidalar */

vida_cap     = 3.2;   // serbest gecis (kapakta)
vida_dis_cap = 2.8;   // kendi disini acar (yatakta)

// Vida ekseni yan duvarin disinda: duvarin icinde olsaydi delik kamera
// yuvasina acilirdi.
vida_x = on_genislik/2 + yan_bosluk + duvar + vida_cap/2 + 0.8;
vida_y = [6.0, 20.0];   // one ve arkaya yayilmis; yakin olsalar kapak
                        // ortadan basar, uclari oynardi

// --- Tilt koluna baglanti (ARAYUZ TANIMI - tilt kolu ayni degerleri kullanacak)
montaj_x = 15.0;
montaj_y = [5.0, 14.0];
montaj_cap     = 3.2;
// SILINDIRIK CEP (counterbore), konik havsa DEGIL: konik olsaydi havsa basli
// vida sart olurdu; duz basli (pan head) vida kullanilsa kafa disarida kalir
// ve KAMERA onun ustune oturup yamulurdu. Silindirik cebe her vida basi siğar.
montaj_bas_cap = 6.6;
montaj_bas_boy = 2.4;   // M3 pan head ~2.0 mm yuksekliginde

/* ------------------------------------------------------- turetilen olculer */

$fn = 72;

on_uc   = -(on_cerceve_kalin + derinlik_bosluk);
arka_uc = derinlik + arka_duvar_kalin;
toplam_boy = arka_uc - on_uc;

dis_yukseklik = on_yukseklik + bosluk;

/*
 * GOVDE GENISLIGI
 * Ilk denemede on genislik kamera + duvar (78.6) olarak alinmisti, ama vida
 * gobekleri y=6..20 arasinda 91 mm'ye cikiyordu: parcanin ORTASI sisiyor,
 * onu ve arkasi dar kaliyordu. "Tasarlanmis" degil "yamali" duruyordu.
 *
 * Cozum: on genisligi gobek genisligine esitlemek. Govde onden cebin bittigi
 * noktaya (y=18) kadar SABIT, oradan sonra daraliyor. Daralma cepten sonra
 * basladigi icin oturmayi hic etkilemiyor.
 */
dis_g_on   = 2 * (vida_x + gobek_r);
dis_g_arka = arka_genislik + 2*yan_bosluk + 2*duvar;

arka_z0 = (on_yukseklik - arka_yukseklik) / 2;
function arka_x(sagdan) = arka_genislik/2 - sagdan;
function arka_z(alttan) = arka_z0 + alttan;

// Kameranin ust yuzeyi YATAY DEGIL: govde daraldigi icin on 31.0'dan arka
// 26.5'e iniyor. Kapagin bastirma kamasi bu egime uymali.
kamera_ust_egim = (on_yukseklik - (arka_z0 + arka_yukseklik)) / derinlik;
function kamera_ust_z(y) = on_yukseklik - kamera_ust_egim * y;

/*
 * KAMERAYI ASAGI TUTMAK
 *
 * Ilk denemede kapaga, kameranin ust yuzeyi boyunca uzanan DOGRUSAL bir kama
 * konmustu. Yanlisti: govde egrisel daraldigi icin ust yuzey de egrisel
 * aliyor; dogrusal kama ya ortada batar ya uclarda bosluk birakir.
 *
 * Cozum yine ayni prensip: BILMEDIGIMIZ YUZEYE DOKUNMA.
 *   on  -> yukseklik kesin biliniyor (31.0) -> dar bir bastirma cikintisi
 *   arka-> ust yuzey bilinmiyor -> kameraya hic dokunma, bunun yerine
 *          MENTESEYI KANALDA KILITLE. Kapaktan inen bir dil mentese
 *          yariginin ustunu kapatir, mentese kanaldan cikamaz, kamera
 *          arkadan kalkamaz. Tamamen bizim cizdigimiz geometriye dayaniyor.
 */
bastirma = 0.3;

// On bastirma cikintisi - sadece kameranin on ucunda, yuksekligin kesin
// bilindigi yerde temas ediyor
on_rib_y1 = 1.5;
on_rib_y2 = 5.0;
on_rib_genislik = 40.0;
on_rib_yukseklik = dis_yukseklik - on_yukseklik + bastirma;

// Mentese kilidi - kapaktan mentese yarigina inen dil.
// Ilk basimda 2.25 mm kisaltildi: dil tam boyuyla yarigin dibine dayaniyor
// ve kapagin oturmasini engelliyordu.
mentese_kilit_kisalt = 2.25;
mentese_kilit_z = arka_z(mentese_eksen_alttan) + mentese_cap/2 + bosluk;
mentese_kilit_derinlik = dis_yukseklik - mentese_kilit_z - mentese_kilit_kisalt;

kapak_kalin = 4.0;

// On aciklik olculeri (hem yatak hem kapak kullaniyor)
ac_genislik = on_genislik  - 2*on_lip;
ac_yukseklik= on_yukseklik - 2*on_lip;
ac_ust_z    = on_yukseklik/2 + ac_yukseklik/2;   // acikligin ust kenari

// Kapagin on dili: acikligin ustunde kalan bosluğu dolduruyor.
// Yatakta ust cikinti birakamadik (61 mm koprü olusurdu), ama kapak
// kameradan SONRA takildigi icin onun dili montaji engellemiyor.
dil_derinlik = dis_yukseklik - ac_ust_z;
dil_bosluk   = 0.8;

/* ----------------------------------------------------------- yardimcilar */

module yuvarlak_dikdortgen(g, y, r) {
    hull() for (sx = [-1, 1], sy = [-1, 1])
        translate([sx * (g/2 - r), sy * (y/2 - r)]) circle(r);
}

/*
 * PLAN SILUETI (XY duzlemi, yukaridan bakis)
 * Onde genis, arkada dar, koseleri yuvarlak. Vida gobekleri de bu hull'un
 * icinde -> ayri cubuk gibi durmuyorlar, govdeye kaynasiyorlar.
 */
module plan() {
    hull() {
        for (s = [-1, 1]) {
            translate([s * (dis_g_on/2 - kose_r), on_uc + kose_r]) circle(kose_r);
            // Cebin bittigi yere kadar genislik SABIT: cep daralamadigi icin
            // (asagidaki nota bak) govde de daralamaz. Incelme ancak cebin
            // bittigi noktadan (y = derinlik) sonra basliyor - orada zaten
            // cep yok, dolu malzeme var.
            translate([s * (dis_g_on/2 - kose_r), derinlik]) circle(kose_r);
            translate([s * (dis_g_arka/2 - kose_r), arka_uc - kose_r]) circle(kose_r);
            for (y = vida_y) translate([s * vida_x, y]) circle(gobek_r);
        }
    }
}

/*
 * Plan siluetini yukseklige tasiyor ve UST KENARA PAH veriyor.
 * Pah, iki farkli olcekteki extrude'un hull'u ile elde ediliyor - minkowski'ye
 * gore cok daha hizli.
 */
module pahli_govde(h) {
    hull() {
        linear_extrude(h - pah) plan();
        translate([0, 0, h - pah]) linear_extrude(pah) offset(-pah) plan();
    }
}

/*
 * Kamera cebi: ustu acik bosluk.
 *
 * CEP HIC DARALMIYOR - kameranin EN GENIS olcusunde sabit.
 *
 * Neden: govde onden arkaya daraliyor ama EGRISEL daraliyor. Cebi de
 * dogrusal daraltsaydik, govde disa dogru bombeliyse (kalipli plastikte
 * tipik) orta bolgede duvara degerdi. Kameranin genisligi hicbir yerde on
 * olcusunu asamayacagina gore, cebi on olcude sabit tutmak HER profil icin
 * garantili.
 *
 * Bedeli: arkada gereginden genis bir bosluk. Gorunurde bir sorun degil,
 * cunku govde disaridan yine daraliyor - sadece cebin bittigi noktadan
 * sonra.
 */
module kamera_cebi() {
    ic = on_genislik/2 + yan_bosluk;
    r = 2;
    // Cep onde derinlik_bosluk kadar uzuyor: kamera ile on cerceve arasinda
    // pay kalsin, kamera kisilmasin.
    linear_extrude(dis_yukseklik + 10)
        hull() for (s = [-1, 1]) {
            translate([s * (ic - r), -derinlik_bosluk + r]) circle(r);
            translate([s * (ic - r), derinlik - r])         circle(r);
        }
}

/* ------------------------------------------------------------ ozellikler */

// Mentese: yatay eksenli kanal + ustten dikey giris yarigi.
// Kamera yukaridan indigi icin mentese once yariktan iner, sonra kanala
// oturur. Yarik ayni zamanda donmeye karsi kilit.
module mentese_yuvasi() {
    m_eksen_y = derinlik + mentese_cap/2;   // silindir yuzeye tegetten oturuyor
    m_eksen_z = arka_z(mentese_eksen_alttan);
    m_sag = arka_x(mentese_sag_uc);
    m_sol = m_sag - mentese_uzunluk;

    translate([m_sol - bosluk/2, derinlik - 0.1, m_eksen_z])
        cube([mentese_uzunluk + bosluk, mentese_tasma + bosluk + 0.1, dis_yukseklik]);

    translate([m_sol - bosluk/2, m_eksen_y, m_eksen_z])
        rotate([0, 90, 0])
            cylinder(h = mentese_uzunluk + bosluk, d = mentese_cap + bosluk);
}

// Kablo: yatay delik + ustten dikey yarik (kablo kamerayla birlikte insin)
module kablo_yuvasi() {
    k_x = arka_x(kablo_sagdan);
    k_z = arka_z(kablo_alttan);
    k_d = kablo_cap + kablo_bosluk;

    translate([k_x, derinlik - 0.1, k_z])
        rotate([-90, 0, 0]) cylinder(h = arka_duvar_kalin + 2, d = k_d);
    translate([k_x - k_d/2, derinlik - 0.1, k_z])
        cube([k_d, arka_duvar_kalin + 2, dis_yukseklik]);
}

/*
 * On aciklik: kamera kesitinden on_lip kadar kucuk -> kalan malzeme kamerayi
 * one kacmaktan alikoyan cikinti.
 *
 * USTU ACIK, ve bu bilincli bir karar:
 * Kapali birakilsaydi acikligin ustunde 61 mm'lik bir KOPRU olusurdu. O
 * mesafe sarkar ve gorunen on yuzeyde cirkin bir kenar birakir. Kendi kendini
 * destekleyen 45 derecelik bir cati da yapilamiyor - acikligin ustunde sadece
 * 5.4 mm bosluk var, 45 derece ile ancak ~10 mm aciklik kapatilabilir.
 *
 * Ust cikintiya zaten ihtiyac yok: one kacmayi ALT ve YAN cikintilar
 * engelliyor, ustu de kapak kapatiyor. Boylece parca hic DESTEK GEREKTIRMIYOR.
 */
module on_aciklik() {
    translate([0, on_uc - 1, on_yukseklik/2])
        rotate([-90, 0, 0]) linear_extrude(on_cerceve_kalin + 2)
            yuvarlak_dikdortgen(ac_genislik, ac_yukseklik,
                                max(1.5, kose_r - on_lip/2));

    // acikligin ustunu tamamen ac - kopru olusmasin
    translate([-ac_genislik/2, on_uc - 1, on_yukseklik/2])
        cube([ac_genislik, on_cerceve_kalin + 2, dis_yukseklik]);
}

/*
 * KANIRTMA YUVASI
 * Kamera oturduktan sonra cikarmak icin tutacak yer yok: yan duvarlar
 * kamerayla ayni yukseklikte, ustten kavranamiyor.
 *
 * Cozum: on cikintinin ALT bolumune ortadan bir cantik. Duz tornavida
 * onden girip kameranin on alt kenarinin altina ulasiyor ve kaldiriyor.
 * Ayrica tabanda sig bir cukur var ki tornavidanin ucu kameranin altina
 * rahat girsin.
 *
 * Cikintinin gerisi (61 - 16 = 45 mm) one kacmayi engellemeye devam ediyor.
 */
kanirtma_genislik = 16.0;
kanirtma_derinlik = 2.5;   // tabandaki cukurun derinligi

module kanirtma_yuvasi() {
    // on cikintinin alt ortasindan cantik (cerceveyi bastan sona keser)
    translate([-kanirtma_genislik/2, on_uc - 1, -taban - 1])
        cube([kanirtma_genislik,
              on_cerceve_kalin + derinlik_bosluk + 2,
              taban + 1 + on_yukseklik/2 - ac_yukseklik/2]);

    // tabanda sig cukur - tornavida ucu kameranin altina girebilsin
    translate([0, -derinlik_bosluk, -kanirtma_derinlik])
        linear_extrude(kanirtma_derinlik + 0.01)
            hull() for (y = [2, 8])
                translate([0, y]) circle(d = kanirtma_genislik);
}

/* ---------------------------------------------------------------- yatak */

module yatak() {
    difference() {
        translate([0, 0, -taban]) pahli_govde(taban + dis_yukseklik);

        kamera_cebi();
        on_aciklik();
        mentese_yuvasi();
        kablo_yuvasi();
        kanirtma_yuvasi();

        // Kapak vidalari - yatakta vida kendi disini acar
        for (s = [-1, 1], y = vida_y)
            translate([s * vida_x, y, -taban - 1])
                cylinder(h = dis_yukseklik + taban + 2, d = vida_dis_cap);

        // Tilt koluna baglanti - vida yukaridan gecer, kafasi tabana gomulur
        // (kamera bu yuzeyin ustune oturacak, cikinti kalmamali)
        for (s = [-1, 1], y = montaj_y) {
            translate([s * montaj_x, y, -taban - 1])
                cylinder(h = taban + 2, d = montaj_cap);
            translate([s * montaj_x, y, -montaj_bas_boy])
                cylinder(h = montaj_bas_boy + 0.01, d = montaj_bas_cap);
        }
    }
}

/* ---------------------------------------------------------------- kapak */

module kapak() {
    difference() {
        union() {
            pahli_govde(kapak_kalin);

            // ON BASTIRMA CIKINTISI
            // Sadece kameranin on ucunda temas ediyor - yuksekligin kesin
            // bilindigi (31.0 mm) tek yer orasi. Govdenin ortasina ve
            // arkasina dokunmuyor, cunku o bolgedeki egri profil bilinmiyor.
            // Ust plakaya 0.5 mm giriyor: es duzlemli yuzeyler manifold
            // hatasi verirdi (OpenSCAD'in klasik tuzagi).
            translate([-on_rib_genislik/2, on_rib_y1, -on_rib_yukseklik])
                cube([on_rib_genislik, on_rib_y2 - on_rib_y1,
                      on_rib_yukseklik + 0.5]);

            // MENTESE KILIDI
            // Mentese yariginin ustunu kapatan dil. Mentese kanaldan
            // cikamaz -> kamera arkadan kalkamaz. Kameranin bilinmeyen ust
            // yuzeyine hic dokunmadan arka tutusu sagliyor.
            translate([arka_x(mentese_sag_uc) - mentese_uzunluk - bosluk/2 + 0.2,
                       derinlik + 0.2,
                       -mentese_kilit_derinlik])
                cube([mentese_uzunluk + bosluk - 0.4,
                      mentese_tasma + bosluk - 0.4,
                      mentese_kilit_derinlik + 0.5]);

            // On dil: yatakta birakamadigimiz ust cikintinin yerini doldurur.
            // Kamera onceden yerlestigi icin montaji engellemiyor; acikligin
            // ustundeki bosluğu kapatip on yuzeyi tamamliyor.
            translate([-(ac_genislik - dil_bosluk)/2, on_uc, -dil_derinlik])
                cube([ac_genislik - dil_bosluk, on_cerceve_kalin,
                      dil_derinlik + 0.5]);
        }

        for (s = [-1, 1], y = vida_y)
            translate([s * vida_x, y, -8])
                cylinder(h = kapak_kalin + 16, d = vida_cap);

        // Kablo icin ust yarik
        translate([arka_x(kablo_sagdan) - (kablo_cap + kablo_bosluk)/2,
                   derinlik - 4, -8])
            cube([kablo_cap + kablo_bosluk, toplam_boy, kapak_kalin + 16]);
    }
}

/* ------------------------------------------------------------------ test */

module test_parcasi() {
    intersection() {
        yatak();
        translate([-200, derinlik - 6, -50])
            cube([400, arka_duvar_kalin + 8, 200]);
    }
}

/* ----------------------------------------------------------------- render */

// "yok": baska bir dosya include ettiginde kendi yerlesimi cizilmesin
if      (parca == "yok")   ;
else if (parca == "test")  test_parcasi();
else if (parca == "yatak") yatak();
else if (parca == "kapak") kapak();
else {
    yatak();
    translate([0, toplam_boy + 10, taban]) kapak();
}
