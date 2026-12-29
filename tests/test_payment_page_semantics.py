"""Payment safety must distinguish actual requests from normal event copy."""
import unittest
from unittest.mock import Mock
from nmd3.core.navigator import GameNavigator

class PaymentPageSemanticsTests(unittest.TestCase):
    def test_normal_recharge_and_currency_descriptions_are_not_requests(self):
        for t in ("活动期间累计充值达到一定额度即可领取 修罗之剑 可领取 立即充值", "购买次数 今日剩余奖励次数 3/4", "获得勾玉 20 龙玉 外观券", "每日领取累计充值奖励", "战斗失败不消耗勾玉"):
            self.assertFalse(GameNavigator.looks_like_payment_request_text(t),t)
        self.assertFalse(GameNavigator.looks_like_recharge_shop_text("外观券 龙玉 立即充值"))

    def test_explicit_payment_requests_and_recharge_store_remain_blocked(self):
        for t in ("是否消耗60勾玉购买？取消 确定", "确认购买", "确认支付68元", "龙玉不足", "消耗50龙玉", "支付30勾玉", "龙玉充值 一个龙玉 ¥6", "购买确认", "饭团不足"):
            self.assertTrue(GameNavigator.looks_like_payment_request_text(t),t)
        self.assertTrue(GameNavigator.looks_like_recharge_shop_text("龙玉充值 一个龙玉 ¥6"))
        self.assertTrue(GameNavigator.looks_like_purchase_dialog("购买 勾玉"))  # local confirmation remains conservative

    def test_real_reward_can_include_recharge_title_and_jade_not_payment(self):
        self.assertTrue(GameNavigator.is_pure_reward_modal("恭喜获得", "累计充值活动奖励 勾玉×20 确定"))
        self.assertFalse(GameNavigator.is_pure_reward_modal("恭喜获得", "是否消耗50勾玉购买 取消 确定"))
        self.assertFalse(GameNavigator.is_pure_reward_modal("提示", "龙玉充值 一个龙玉 ¥6"))

    def test_recharge_page_recovery_uses_verified_exit_not_fallback_coordinates(self):
        nav=object.__new__(GameNavigator);nav.vision=Mock();nav.vision.read_text_concat.return_value="活动累计充值介绍"
        nav.tap=Mock();nav.tap_text=Mock(return_value=False);nav._find_close_x=Mock(return_value=None)
        self.assertFalse(nav.close_verified_recharge_page(None,"活动期间累计充值 可领取"))
        nav.tap.assert_not_called();nav.tap_text.assert_not_called()
        self.assertFalse(nav.close_verified_recharge_page(None,"龙玉充值 一个龙玉 ¥6"));nav.tap.assert_not_called()
        nav._find_close_x.return_value=(1186,136)
        self.assertTrue(nav.close_verified_recharge_page(None,"龙玉充值 一个龙玉 ¥6"))
        nav.tap.assert_called_once_with(1186,136,wait=.8,check_drift=False)

if __name__=='__main__':unittest.main()
